"""Load Krea 2 components from the original mixed-quantization checkpoints."""

import os
from copy import copy
from weakref import ref

from . import qwen_weights as common
from .krea2_runtime import enabled
from .krea2_int8 import global_hooks
from .convrot import ConvRotLinear, ConvRotW4A4Linear, quantization_config

torch = common.torch
nn = common.nn
F = common.F
safe_open = common.safe_open

TEXT_LAYERS = tuple(range(2, 36, 3))
PROMPT_PREFIX = (
    "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, "
    "spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n"
)
PROMPT_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"


class _Checkpoint:
    """Reuse the key index for bias lookups and only the current quantization descriptor."""

    def __init__(self, source, keys):
        self.source = source
        self._keys = keys
        self._name = self._metadata = None

    def keys(self):
        return self._keys

    def get_tensor(self, name):
        if not name.endswith(".comfy_quant"):
            return self.source.get_tensor(name)
        if name != self._name:
            self._metadata = self.source.get_tensor(name)
            self._name = name
        return self._metadata


class ScaledLinear(nn.Module):
    """Keep FP8 and small unrotated INT8 weights packed between projections."""

    def __init__(self, weight, scale, bias):
        super().__init__()
        if weight.ndim != 2 or scale.dtype != torch.float32 or scale.numel() not in (1, weight.shape[0]):
            raise ValueError("Expected a packed linear weight and a scalar or per-row FP32 scale.")
        self.out_features, self.in_features = weight.shape
        self.register_buffer("weight", weight)
        self.register_buffer("scale", scale.reshape(-1, 1))
        self.register_buffer("bias", bias)

    def forward(self, values):
        weight = self.weight.to(values.dtype)
        weight.mul_(self.scale.to(values.dtype))
        bias = self.bias.to(values.dtype) if self.bias is not None else None
        return F.linear(values, weight, bias)


def load_linear(checkpoint, name):
    config = quantization_config(checkpoint, name)
    kind = config.get("format")
    if kind == "int8_tensorwise" and config.get("convrot", config.get("params", {}).get("convrot", False)):
        return ConvRotLinear.from_checkpoint(checkpoint, name)
    if kind == "convrot_w4a4":
        return ConvRotW4A4Linear.from_checkpoint(checkpoint, name)
    dtype = {"int8_tensorwise": torch.int8, "float8_e4m3fn": torch.float8_e4m3fn}.get(kind)
    if dtype is None:
        raise ValueError(f"Unsupported Krea 2 quantization for {name}: {kind}.")
    weight = checkpoint.get_tensor(f"{name}.weight")
    if weight.dtype != dtype:
        raise ValueError(f"Unexpected quantized Krea 2 weight dtype for {name}.")
    bias = f"{name}.bias"
    return ScaledLinear(weight, checkpoint.get_tensor(f"{name}.weight_scale"),
                        checkpoint.get_tensor(bias) if bias in checkpoint.keys() else None)


def encode_prompt(path, tokenizer, prompt, device, check, *, load_model=None, load_with_tokens=None):
    from transformers import Qwen3VLTextConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel

    spec = common.config("text_encoder")["text_config"]
    spec.update(hidden_size=2560, intermediate_size=9728)
    config = Qwen3VLTextConfig(**spec, attn_implementation="sdpa")
    tokens = tokenizer.encode(PROMPT_PREFIX + prompt.strip() + PROMPT_SUFFIX, add_special_tokens=False)
    if len(tokens) > 4096:
        raise ValueError("The Krea 2 prompt exceeds 4096 tokens.")
    prefix = len(tokenizer.encode(PROMPT_PREFIX, add_special_tokens=False))

    def load(target):
        with torch.device("meta"):
            model = Qwen3VLTextModel(config)
        model.rotary_emb = type(model.rotary_emb)(config=config, device=target)
        with safe_open(path, framework="pt", device="cpu") as checkpoint:
            keys = set(checkpoint.keys())
            if enabled():
                checkpoint = _Checkpoint(checkpoint, keys)
            prefix = "model."
            if "model.embed_tokens.weight" not in keys and "model.language_model.embed_tokens.weight" in keys:
                prefix = "model.language_model."
            return common.load_weights(model, checkpoint, keys, lambda name: prefix + name,
                                       target, check, linear_loader=load_linear)

    if load_with_tokens is not None:
        model = load_with_tokens(load, len(tokens))
    else:
        model = load_model(load) if load_model is not None else load(device)
    ids = torch.tensor([tokens], dtype=torch.long, device=device)
    layers = model(input_ids=ids, use_cache=False, output_hidden_states=True).hidden_states
    return torch.stack([layers[index][:, prefix:] for index in TEXT_LAYERS], dim=2).cpu()


def transformer_key_map(keys):
    from diffusers.loaders.single_file_utils import convert_krea2_transformer_checkpoint_to_diffusers

    # Block modulation values are reshaped at load time. Map all other keys
    # without materializing the checkpoint tensors.
    names = {name: name for name in keys if not name.endswith(".mod.lin")}
    mapping = convert_krea2_transformer_checkpoint_to_diffusers(names)
    for name in keys:
        if name.startswith("blocks.") and name.endswith(".mod.lin"):
            index = name.split(".")[1]
            mapping[f"transformer_blocks.{index}.scale_shift_table"] = name
    return mapping


def load_transformer(path, device, check):
    from diffusers import Krea2Transformer2DModel

    with torch.device("meta"):
        model = Krea2Transformer2DModel()
    with safe_open(path, framework="pt", device="cpu") as checkpoint:
        keys = set(checkpoint.keys())
        if enabled():
            checkpoint = _Checkpoint(checkpoint, keys)
        mapping = transformer_key_map(keys)
        model.lora_aliases = {
            source.removeprefix("model.diffusion_model.").removesuffix(".weight"): name.removesuffix(".weight")
            for name, source in mapping.items() if name.endswith(".weight")
        }

        def prepare(name, weight, target):
            if name.startswith("transformer_blocks.") and name.endswith(".scale_shift_table"):
                weight = weight.reshape(target.shape)
            return weight

        return common.load_weights(model, checkpoint, keys, mapping.get, device, check,
                                   linear_loader=load_linear, prepare=prepare, fp32_norm=True)


def load_vae(path, device, check, *, encode=False):
    from diffusers import AutoencoderKLQwenImage
    from diffusers.loaders.single_file_utils import convert_wan_vae_to_diffusers

    with torch.device("meta"):
        model = AutoencoderKLQwenImage()
    # Diffusers counts causal convolutions on both halves when clearing its
    # temporal cache. Keep an empty module for the unused direction.
    if encode:
        model.decoder = nn.Identity()
        model.post_quant_conv = None
    else:
        model.encoder = nn.Identity()
        model.quant_conv = None
    with safe_open(path, framework="pt", device="cpu") as checkpoint:
        keys = set(checkpoint.keys())
        mapping = convert_wan_vae_to_diffusers(dict(zip(keys, keys)))
        return common.load_weights(model, checkpoint, keys, mapping.get, device, check)


class _StaticInput(nn.Module):
    """Reuse a deterministic, unmasked projection only for this exact input tensor."""

    def __init__(self, layer):
        super().__init__()
        self.layer = layer
        self.source = self.output = None

    def forward(self, tensor, **kwargs):
        if kwargs and (set(kwargs) != {"attention_mask"} or kwargs["attention_mask"] is not None):
            return self.layer(tensor, **kwargs)
        if tensor is not self.source:
            self.output = self.layer(tensor, **kwargs)
            self.source = tensor
        return self.output


class _RotaryInput(nn.Module):
    """Keep immutable angle tables across steps, even with mutable consumers."""

    def __init__(self, layer):
        super().__init__()
        self.layer = layer
        self.source = self.output = self.versions = None

    def forward(self, tensor):
        # An image block or attention hook may edit the angles in place.
        # Version reads are local, without a GPU copy or synchronization.
        if self.output is not None and tensor is self.source:
            if self.versions == tuple(t._version for t in self.output):
                return self.output
        # Only the small sine/cosine tables need version counters. The
        # surrounding transformer continues to run in inference mode.
        with torch.inference_mode(False), torch.no_grad():
            angles = self.layer(tensor)
        if isinstance(angles, tuple) and all(torch.is_tensor(t) and not t.is_inference() for t in angles):
            self.source, self.output = tensor, angles
            self.versions = tuple(t._version for t in angles)
        else:
            self.output = None
        return angles


_STATIC_INPUTS = ("text_fusion", "txt_in", "rotary_emb")


def _prediction_view(transformer):
    # A private module dictionary per conditioning (including separate CFG sides).
    # All real layers, parameters, DynamicVRAM and LoRA hooks remain shared.
    if (not enabled() or os.getenv("SPAGHUI_KREA2_CACHE") == "0" or torch.is_grad_enabled()
            or transformer.training or "forward" in vars(transformer)
            or not all(name in transformer._modules for name in _STATIC_INPUTS)):
        return transformer
    view = copy(transformer)
    view._modules = transformer._modules.copy()
    for name in _STATIC_INPUTS:
        wrapper = _RotaryInput if name == "rotary_emb" else _StaticInput
        view._modules[name] = wrapper(transformer._modules[name])
    return view


def _rope_config(rope):
    theta, axes = getattr(rope, "theta", None), getattr(rope, "axes_dim", None)
    if (type(theta) in (int, float) and isinstance(axes, (tuple, list))
            and all(type(d) is int for d in axes)):
        return theta, tuple(axes)
    return None


def _projection_snapshot(transformer, embeddings, positions):
    # The processor in a Diffusers attention layer is usually an ordinary
    # callable, invisible to named_modules(). Cache only the native variant.
    from diffusers.models.transformers.transformer_krea2 import Krea2Attention, Krea2AttnProcessor, Krea2RMSNorm

    rope = transformer.rotary_emb
    config = _rope_config(rope)
    if config is None:
        return None
    modules = [transformer]
    for name in _STATIC_INPUTS:
        modules.extend(transformer._modules[name].modules())
    processors = []
    norms = []
    tensors = [(None, None, None, embeddings), (None, None, None, positions)]
    for module in modules:
        if isinstance(module, Krea2Attention):
            if type(module.processor) is not Krea2AttnProcessor:
                return None
            processors.append((module, module.processor))
        if isinstance(module, Krea2RMSNorm):
            # The RMS epsilon is mutable and has no tensor version counter.
            if type(module.eps) not in (int, float):
                return None
            norms.append((module, module.eps))
        for key in ("_parameters", "_buffers"):
            for name, tensor in vars(module)[key].items():
                tensors.append((module, key, name, tensor))

    # These branches run after the entry check but before text fusion or
    # RoPE. A hook there can change a cached input during this very step.
    # Inspect their hooks and structure without tracking their weights.
    for name in ("time_embed", "time_mod_proj", "img_in"):
        layer = transformer._modules.get(name)
        if layer is not None:
            modules.extend(layer.modules())
    structure = [(m, type(m).forward, tuple(m._modules.items()), len(m._parameters), len(m._buffers))
                 for m in modules]

    # CPU-only callers can supply small inference tensors without version
    # counters. Bound this fallback across all inputs and weights together.
    remaining = 1 << 20
    stamps = []
    for module, key, name, tensor in tensors:
        if tensor is None:
            stamps.append((module, key, name, None, None))
            continue
        if tensor.is_inference():
            if (tensor.device.type != "cpu" or tensor.nbytes > remaining
                    or tensor.layout != torch.strided or not tensor.is_contiguous()):
                return None
            remaining -= tensor.nbytes
            stamp = tensor.reshape(-1).view(torch.uint8).clone()
        else:
            stamp = tensor._version
        # Do not keep an evicted DynamicVRAM allocation alive.
        stamps.append((module, key, name, ref(tensor), stamp))
    return structure, processors, norms, stamps, rope, config


def _projection_changed(snapshot, residency_hooks):
    # DynamicVRAM's own hooks only manage placement and can safely be skipped.
    if snapshot is None or torch.is_grad_enabled() or global_hooks():
        return True
    structure, processors, norms, stamps, rope, config = snapshot
    if _rope_config(rope) != config:
        return True
    for module, eps in norms:
        if type(module.eps) not in (int, float) or module.eps != eps:
            return True
    for module, processor in processors:
        if (module.processor is not processor or processor._attention_backend is not None
                or processor._parallel_config is not None):
            return True
    for module, forward, children, params, buffers in structure:
        if (module.training or "forward" in vars(module) or type(module).forward is not forward
                or len(module._parameters) != params or len(module._buffers) != buffers
                or len(module._modules) != len(children)
                or any(module._modules.get(name) is not child for name, child in children)):
            return True
        for hooks in (module._forward_pre_hooks, module._forward_hooks):
            if hooks and not residency_hooks.issuperset(hooks):
                return True
    for module, key, name, source, stamp in stamps:
        tensor = source() if source is not None else None
        if source is not None and tensor is None:
            return True
        if module is not None and vars(module)[key].get(name) is not tensor:
            return True
        if isinstance(stamp, int):
            if tensor._version != stamp:
                return True
        elif stamp is not None:
            if (tensor.device.type != "cpu" or not tensor.is_contiguous()
                    or not torch.equal(tensor.reshape(-1).view(torch.uint8), stamp)):
                return True
    return False


def predict_with(transformer, conditioning, times, height, width, device, *, memory=None):
    from diffusers import Krea2Pipeline

    def prepare_inputs():
        embeddings = conditioning.embeddings.to(device=device, dtype=torch.bfloat16)
        positions = Krea2Pipeline.prepare_position_ids(embeddings.shape[1], height, width, device)
        return embeddings, positions

    view = _prediction_view(transformer)
    if view is transformer:
        embeddings, positions = prepare_inputs()
    else:
        # Keep counters on the device copies. A no-op .to() may still return an
        # unversioned tensor, in which case the snapshot decides whether to cache.
        with torch.inference_mode(False), torch.no_grad():
            embeddings, positions = prepare_inputs()
        snapshot = _projection_snapshot(transformer, embeddings, positions)
        entry = memory.models.get("transformer") if memory is not None else None
        residency_hooks = {h.id for unit in entry[1] for h in unit.hooks} if entry else set()

    def predict(values, sigma):
        nonlocal view, snapshot
        if view is not transformer and _projection_changed(snapshot, residency_hooks):
            # Keep caching off for this conditioning even if the hook removes itself.
            view = transformer
            snapshot = ()
        return view(hidden_states=values.to(torch.bfloat16), encoder_hidden_states=embeddings,
                    timestep=times[sigma], position_ids=positions, return_dict=False)[0].float()

    return predict


def pack(values, height, width):
    return values.reshape(1, 16, height, 2, width, 2).permute(0, 2, 4, 1, 3, 5).reshape(1, height * width, 64)


def unpack(values, height, width):
    return values.reshape(1, height, width, 16, 2, 2).permute(0, 3, 1, 4, 2, 5).reshape(1, 16, 1, height * 2, width * 2)
