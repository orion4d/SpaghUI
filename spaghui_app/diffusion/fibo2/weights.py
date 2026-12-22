"""CPU-backed model construction. No checkpoint is loaded into a dense GPU state dict."""
from contextlib import contextmanager
import re
from time import monotonic
import torch
from safetensors import safe_open
from .. import qwen_weights
from ..dynamic_vram import DynamicVRAM
from ..flux2_vae.tiling import available_vram
from ..convrot import ConvRotLinear, quantization_config
from ..values import component
from .network import FiboFlow, Architecture

MIB = 2**20
GPU = "cuda:0"


def selected(value, kind):
    ref = component(value, kind)
    stat = ref.path.stat()
    if (stat.st_mtime_ns, stat.st_size) != ref.signature:
        raise ValueError("The selected checkpoint changed. Reselect it.")
    if ref.loras:
        raise ValueError("FIBO DEV4 accepts complete checkpoints, including fine-tunes with merged weights. Disconnect the separate LoRA stack.")
    return ref


def validate_encoder(path):
    if re.search(r"(?:^|[_. -])(?:fp8|int4|w4a4)(?:$|[_. -])", path.stem, re.I):
        raise ValueError("FIBO needs Qwen3-VL 4B BF16 or INT8 ConvRot. Change Load Text Encoder.")


def layout(ck):
    keys = set(ck.keys())
    prefix = next((p for p in ("", "model.diffusion_model.", "diffusion_model.")
                   if p+"perceiver.latent_queries" in keys and p+"layers.0.attention.qkv.weight" in keys), None)
    if prefix is None:
        raise ValueError("Select a compatible FIBO 2.0 checkpoint with the expected DiT tensors.")
    def shape(key):
        if prefix+key not in keys:
            raise ValueError("Incomplete FIBO checkpoint, missing "+key)
        return tuple(ck.get_slice(prefix+key).get_shape())
    if (shape("perceiver.latent_queries") != (512, 3584) or shape("x_embedder.weight") != (3584, 128)
            or shape("final_layer.linear.weight") != (128, 3584)):
        raise ValueError("Unexpected FIBO 2.0 dimensions.")
    fused = prefix+"layers.0.feed_forward.w13.weight" in keys
    projection = shape("layers.0.feed_forward.w2.weight")
    if len(projection) != 2 or projection[0] != 3584:
        raise ValueError("Invalid FIBO feed-forward projection.")
    inner = projection[1]
    if not 9500 <= inner <= 9728:
        raise ValueError("Unsupported FIBO feed-forward width.")
    spec = Architecture(inner=inner, fused=fused)
    # Check only the existing tensor index. Names and values of fine-tunes are unrestricted.
    for stem, count in (("layers", spec.depth), ("noise_refiner", spec.refiners),
                        ("perceiver.layers", spec.readers)):
        root = prefix + stem + "."
        indices = {k[len(root):].partition(".")[0] for k in keys if k.startswith(root)}
        if indices != {str(i) for i in range(count)}:
            raise ValueError(f"Incompatible FIBO {stem}: expected {count} consecutive blocks starting at 0.")
    gates = {prefix+f"layers.{i}.cross_attn_gate" for i in spec.injection}
    if {k for k in keys if k.startswith(prefix+"layers.") and k.endswith(".cross_attn_gate")} != gates:
        raise ValueError("Incompatible FIBO conditioning layers.")
    return prefix, spec


def linear(ck, name):
    cfg = quantization_config(ck, name)
    if cfg.get("format") != "int8_tensorwise":
        raise ValueError("Choose BF16 or INT8 ConvRot for FIBO 2.0.")
    params = cfg.get("params", {})
    if not isinstance(params, dict):
        raise ValueError("Invalid FIBO quantization parameters for " + name)
    if cfg.get("convrot", params.get("convrot", False)):
        return ConvRotLinear.from_checkpoint(ck, name)
    from ..krea2_weights import ScaledLinear
    weight = ck.get_tensor(name+".weight")
    if weight.dtype != torch.int8:
        raise ValueError("FIBO expected an INT8 weight for " + name)
    bias = ck.get_tensor(name+".bias") if name+".bias" in ck.keys() else None
    return ScaledLinear(weight, ck.get_tensor(name+".weight_scale"), bias)


def assign(model, ck, prefix, check):
    keys = set(ck.keys())
    if isinstance(model, FiboFlow):
        # The shared loader reads only requested keys. Reject extra trainable projections
        # under this DiT, but leave quantization data and unrelated namespaces alone.
        roots = tuple(prefix+name+"." for name, _ in model.named_children())
        expected = {prefix+name for name, _ in model.named_parameters()}
        for key in keys:
            if key.endswith((".weight", ".bias")) and key.startswith(roots) and key not in expected:
                raise ValueError("Unexpected FIBO parameter: "+key)
    for i, (name, layer) in enumerate(model.named_modules()):
        if i % 64 == 0:
            check()
        if not isinstance(layer, (torch.nn.Linear, torch.nn.Embedding)):
            continue
        base = prefix + name
        if base+".comfy_quant" not in keys:
            if base+".weight_scale" in keys or (base+".weight" in keys and
                    ck.get_slice(base+".weight").get_dtype().startswith("F8")):
                raise ValueError("Unsupported scaled or FP8 weight for "+base+". Select BF16 or INT8 ConvRot.")
        elif isinstance(layer, torch.nn.Linear):
            if (layer.bias is not None) != (prefix+name+".bias" in keys):
                raise ValueError("Inconsistent bias in "+name)
    loaded = qwen_weights.load_weights(model, ck, keys, lambda k: prefix+k, "cpu", check,
                                       linear_loader=linear)
    if any(v.is_meta for v in (*loaded.buffers(), *loaded.parameters())):
        raise ValueError("Uninitialized tensor in FIBO checkpoint.")
    return loaded


def flow(path, check):
    with safe_open(str(path), framework="pt", device="cpu") as ck:
        prefix, spec = layout(ck)
        with torch.device("meta"):
            net = FiboFlow(spec)
        return assign(net, ck, prefix, check)


def qwen_skeleton(vision):
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig, Qwen3VLVisionConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel, Qwen3VLVisionModel
    config = qwen_weights.config("text_encoder")
    if vision:
        attrs = config["vision_config"]
        attrs.update(depth=24, deepstack_visual_indexes=[5, 11, 17], hidden_size=1024,
                     intermediate_size=4096, out_hidden_size=2560)
        cfg = Qwen3VLVisionConfig(**attrs, attn_implementation="sdpa")
        with torch.device("meta"):
            model = Qwen3VLVisionModel(cfg)
        model.rotary_pos_emb = type(model.rotary_pos_emb)(cfg.hidden_size//cfg.num_heads//2)
    else:
        attrs = config["text_config"]
        attrs.update(hidden_size=2560, intermediate_size=9728)
        cfg = Qwen3VLTextConfig(**attrs, attn_implementation="sdpa")
        with torch.device("meta"):
            model = Qwen3VLTextModel(cfg)
        model.rotary_emb = type(model.rotary_emb)(config=cfg, device="cpu")
    return model


def qwen(path, vision, check):
    roots = ("model.visual.", "visual.", "vision_tower.") if vision else (
        "model.language_model.", "model.", "language_model.", "")
    marker = "patch_embed.proj.weight" if vision else "embed_tokens.weight"
    with safe_open(str(path), framework="pt", device="cpu") as ck:
        keys = set(ck.keys())
        prefix = next((p for p in roots if p+marker in keys), None)
        if prefix is None:
            raise ValueError("FIBO needs a Qwen3-VL 4B checkpoint with a vision tower for image inputs.")
        return assign(qwen_skeleton(vision), ck, prefix, check)


def ram_guard(ref, check, *, loading=False):
    """Always poll cancellation. Check RSS at every load checkpoint with an explicit cap."""
    import psutil
    limit = ref.ram_gib * 2**30
    process = psutil.Process() if limit else None
    last = None

    def poll(*, force=False):
        nonlocal last
        check()
        now = monotonic()
        due = force or last is None or now - last >= (.05 if loading else .25)
        if process is not None and (due or loading) and process.memory_info().rss > limit:
            raise ValueError("FIBO exceeded the selected process RAM budget.")
        if due:
            last = now
            if psutil.virtual_memory().available < 256*MIB:
                raise ValueError("FIBO is low on available system memory.")
    return poll


def load_cpu(ref, check, loader, *args):
    """Check the selected loader's budget before opening weights, during reads and at return."""
    poll = ram_guard(ref, check, loading=True)
    poll()
    result = loader(ref.path, *args, poll)
    poll(force=True)
    return result


@contextmanager
def phase(module, ref, name, reserve, check):
    device = DynamicVRAM(GPU, lambda: available_vram(ref))
    tag = "fibo2."+name
    poll = ram_guard(ref, check)
    try:
        poll()
        device.add(tag, module)
        shared, blocks = device.models[tag]
        resident = ref.memory_mode == "resident"
        # Use the exact groups registered by DynamicVRAM, including buffers.
        # Full GPU keeps every block. Streaming needs room for the largest one.
        block_bytes = [block.size for block in blocks]
        minimum = shared.size + (sum(block_bytes) if resident else max(block_bytes, default=0))
        workspace = reserve(minimum) if callable(reserve) else reserve
        if resident and minimum + workspace > available_vram(ref):
            raise ValueError("FIBO does not fit the Full GPU budget. Select Dynamic VRAM.")
        device.activate(tag, int(workspace), poll)
        yield poll
        poll(force=True)
    finally:
        device.remove(tag)
