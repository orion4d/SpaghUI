"""Bindings for ERNIE single files and SpaghUI's CPU-backed layer manager."""
from contextlib import contextmanager
from dataclasses import replace
from time import monotonic

import torch
from torch import nn
from safetensors import safe_open
from studio_log import log
from ..convrot import ConvRotLinear, quantization_config
from ..dynamic_vram import DynamicVRAM
from ..flux2_vae.tiling import available_vram
from ..values import component
from .network import Flow
from .streaming import extra_slot, prefetch

GPU = "cuda:0"
MIB = 2**20
GIB = 2**30


def selected(value, kind):
    ref = component(value, kind)
    stat = ref.path.stat()
    if (stat.st_mtime_ns, stat.st_size) != ref.signature:
        raise ValueError("The selected checkpoint changed. Reselect it.")
    if ref.loras:
        raise ValueError("ERNIE-Image needs a complete checkpoint. Disconnect the separate LoRA stack.")
    return ref


def bind(model, ck, prefix, check, *, dit=False, encoder=False):
    keys = set(ck.keys())
    target = model.state_dict()
    if dit:
        names = {prefix+k for k in target}
        roots = tuple(prefix+k+"." for k,_ in model.named_children())
        for key in keys:
            if key.startswith(roots) and key.endswith((".weight", ".bias")) and key not in names:
                raise ValueError("Unexpected ERNIE parameter: "+key)
    state = {}
    packed = set()
    for i, (name, tensor) in enumerate(target.items()):
        if i % 16 == 0:
            check()
        full = prefix+name
        if full not in keys:
            raise ValueError("Missing ERNIE parameter: "+full)
        info = ck.get_slice(full)
        if tuple(info.get_shape()) != tuple(tensor.shape):
            raise ValueError("Wrong shape for ERNIE parameter: "+full)
        base = name.rsplit(".", 1)[0]
        if base in packed:
            continue
        if info.get_dtype() == "I8" and name.endswith(".weight"):
            layer = model.get_submodule(base)
            if not (dit or encoder) or not isinstance(layer, nn.Linear):
                raise ValueError("INT8 ConvRot is supported only on linear projections of the ERNIE DiT and Ministral encoder.")
            root = prefix+base
            if root+".comfy_quant" not in keys or root+".weight_scale" not in keys:
                raise ValueError("Missing ConvRot data for "+root)
            config = quantization_config(ck, root)
            params = config.get("params", {})
            # The original milo01 export only records the convrot flag.
            if (not isinstance(params, dict) or config.get("format","int8_tensorwise") != "int8_tensorwise"
                    or config.get("convrot", params.get("convrot")) is not True
                    or config.get("full_precision_matrix_mult",params.get("full_precision_matrix_mult",False))):
                raise ValueError("Unsupported INT8 configuration: "+root)
            group = config.get("convrot_groupsize", params.get("convrot_groupsize", 256))
            if type(group) is not int:
                raise ValueError("Invalid ConvRot group size: "+root)
            bias = ck.get_tensor(root+".bias") if root+".bias" in keys else None
            if (layer.bias is None) != (bias is None):
                raise ValueError("Invalid bias for "+root)
            quant = ConvRotLinear(ck.get_tensor(full), ck.get_tensor(root+".weight_scale"), bias, group)
            model.set_submodule(base, quant)
            packed.add(base)
            continue
        if info.get_dtype() not in ("BF16", "F16", "F32") or prefix+base+".comfy_quant" in keys:
            raise ValueError("Unsupported weight format for "+full)
        state[name] = ck.get_tensor(full).to(torch.bfloat16)
    for name in packed:
        state.update({name+"."+k:v for k,v in model.get_submodule(name).state_dict().items()})
    model.load_state_dict(state, strict=True, assign=True)
    if any(v.is_meta for v in (*model.buffers(), *model.parameters())):
        raise ValueError("Uninitialized tensor in ERNIE model.")
    return model.eval().requires_grad_(False)


def prefix_for(ck, prefixes, marker):
    keys = set(ck.keys())
    for prefix in prefixes:
        if prefix+marker in keys:
            return prefix
    raise ValueError("Wrong ERNIE-Image model. Expected "+marker)


def flow(path, check):
    with safe_open(str(path), framework="pt", device="cpu") as ck:
        root = prefix_for(ck, ("", "model.diffusion_model.", "diffusion_model."), "layers.0.mlp.linear_fc2.weight")
        with torch.device("meta"):
            net = Flow()
        return bind(net, ck, root, check, dit=True)


def language_model():
    from transformers import Ministral3Config, Ministral3Model
    config = Ministral3Config(
        vocab_size=131072, hidden_size=3072, intermediate_size=9216, head_dim=128,
        num_hidden_layers=26, num_attention_heads=32, num_key_value_heads=8,
        max_position_embeddings=262144, rms_norm_eps=1e-5, sliding_window=None,
        bos_token_id=1, eos_token_id=2, pad_token_id=11, tie_word_embeddings=True,
        rope_parameters=dict(rope_type="yarn", rope_theta=1000000., factor=16.,
                             beta_fast=32., beta_slow=1., original_max_position_embeddings=16384,
                             mscale=1., mscale_all_dim=1., llama_4_scaling_beta=.1),
        attn_implementation="sdpa")
    with torch.device("meta"):
        model = Ministral3Model(config)
    model.rotary_emb = type(model.rotary_emb)(config=config)
    return model


def ministral(path, enhancer, check):
    with safe_open(str(path), framework="pt", device="cpu") as ck:
        root = prefix_for(ck, ("model.", "model.language_model.", "language_model.", ""), "embed_tokens.weight")
        # These exports share the same language backbone. Only the image
        # encoder includes the vision tower and multimodal projector.
        keys = ck.keys()
        vision = any(k.startswith(("vision_tower.", "model.vision_tower.")) for k in keys)
        projector = any(k.startswith(("multi_modal_projector.", "model.multi_modal_projector.")) for k in keys)
        if enhancer and (vision or projector):
            raise ValueError("Prompt rewriting requires ERNIE-Image Prompt Enhancer.")
        if not enhancer and not (vision and projector):
            raise ValueError("Image generation requires the full Ministral 3B encoder (BF16 or INT8 ConvRot).")
        net = bind(language_model(), ck, root, check, encoder=not enhancer)
    if not enhancer:
        # The conditioning is the penultimate state, before final RMSNorm.
        net.layers = net.layers[:-1]
        net.norm = nn.Identity()
    return net


def ram_guard(ref, check, *, loading=False):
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
            raise ValueError("ERNIE exceeded the process RAM budget.")
        if due:
            last = now
            if psutil.virtual_memory().available < 256*MIB:
                raise ValueError("ERNIE is low on available system memory.")
    return poll


def load_cpu(ref, check, loader, *args):
    poll = ram_guard(ref, check, loading=True)
    poll()
    result = loader(ref.path, *args, poll)
    poll(force=True)
    return result


def auto_dit(ref, minimum, full, workspace):
    # The allocator can report reusable pages even when the desktop driver
    # is already paging. Check raw free memory once, before loading weights.
    free, _ = torch.cuda.mem_get_info(0)
    total = torch.cuda.get_device_properties(0).total_memory
    used = torch.cuda.memory_allocated(0)
    guard = min(2*GIB, total//8)
    room = available_vram(ref)
    if full + workspace <= min(room, free - guard):
        return ref

    # Streaming needs headroom for incoming weights and allocator overhead.
    # Preserve the minimum runnable plan for large images and small GPUs.
    target = min(total - min(8*GIB, total//2), used + free - guard)
    floor = used + minimum + workspace + 384*MIB
    ceiling = used + room + 384*MIB
    budget = min(ceiling, max(floor, target))
    log.info("ERNIE · DiT auto · %.2f GiB budget · %.0f MiB CUDA free before load",
             budget/GIB, free/MIB)
    return replace(ref, vram_gib=budget/GIB)


@contextmanager
def phase(module, ref, name, reserve, check):
    plan = ref
    device = DynamicVRAM(GPU, lambda: available_vram(plan))
    tag = "ernie."+name
    poll = ram_guard(ref, check)
    try:
        poll()
        device.add(tag, module)
        shared, blocks = device.models[tag]
        resident = ref.memory_mode == "resident"
        sizes = [block.size for block in blocks]
        minimum = shared.size + (sum(sizes) if resident else max(sizes, default=0))
        workspace = reserve(minimum) if callable(reserve) else reserve
        if (name == "dit" and ref.memory_mode == "dynamic" and
                torch.device(GPU).type == "cuda" and not ref.vram_gib):
            plan = auto_dit(ref, minimum, shared.size + sum(sizes), workspace)
        if resident and minimum + workspace > available_vram(ref):
            raise ValueError("ERNIE does not fit the Full GPU budget. Select Dynamic VRAM.")
        extra = extra_slot(device, tag, module, plan, workspace) if name == "dit" else 0
        device.activate(tag, int(workspace + extra), poll)
        with prefetch(device, tag, module, extra, workspace, poll):
            yield poll
        poll(force=True)
    finally:
        device.remove(tag)
