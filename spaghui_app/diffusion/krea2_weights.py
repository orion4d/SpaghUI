"""Load Krea 2 components from the original mixed-quantization checkpoints."""

from . import qwen_weights as common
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


def encode_prompt(path, tokenizer, prompt, device, check, *, load_model=None):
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
            prefix = "model."
            if "model.embed_tokens.weight" not in keys and "model.language_model.embed_tokens.weight" in keys:
                prefix = "model.language_model."
            return common.load_weights(model, checkpoint, keys, lambda name: prefix + name,
                                       target, check, linear_loader=load_linear)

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


def predict_with(transformer, conditioning, times, height, width, device):
    from diffusers import Krea2Pipeline

    embeddings = conditioning.embeddings.to(device=device, dtype=torch.bfloat16)
    positions = Krea2Pipeline.prepare_position_ids(embeddings.shape[1], height, width, device)

    def predict(values, sigma):
        return transformer(hidden_states=values.to(torch.bfloat16), encoder_hidden_states=embeddings,
                           timestep=times[sigma], position_ids=positions, return_dict=False)[0].float()

    return predict


def pack(values, height, width):
    return values.reshape(1, 16, height, 2, width, 2).permute(0, 2, 4, 1, 3, 5).reshape(1, height * width, 64)


def unpack(values, height, width):
    return values.reshape(1, height, width, 16, 2, 2).permute(0, 3, 1, 4, 2, 5).reshape(1, 16, 1, height * 2, width * 2)
