"""ERNIE-Image text conditioning, Euler flow sampling and FLUX.2 decoding."""
import json
import os
import sys
from time import perf_counter

import torch
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open

from studio_log import log
from ..flux2_vae import tiling
from ..flux2_vae.weights import inspect_vae, load_vae
from . import weights
from .tokenizer import tokenizer


def require_cuda():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("ERNIE-Image requires a CUDA device with BF16 support.")


def park_inactive_models():
    # SpaghUI serializes jobs. Use its shared runtime only if already loaded.
    common = getattr(sys.modules.get("diffusion.qwen21"), "runtime", None)
    if common is not None and any(getattr(common, name, None) is not None
                                  for name in ("transformer", "vae", "vae_encoder")):
        common.park_inactive("ernie_image")


def dimensions(width, height):
    if any(n % 16 or not 64 <= n <= 4096 for n in (width, height)):
        raise ValueError("Use multiples of 16 between 64 and 4096 pixels.")
    return int(width), int(height)


def encode(ref, prompt, negative, cfg, check):
    weights.ram_guard(ref, check)()
    tok = tokenizer(ref)
    sequences = [tok.encode(prompt)]
    if cfg != 1.:
        sequences.append(tok.encode(negative))
    model = weights.load_cpu(ref, check, weights.ministral, False)
    reserve = 256*weights.MIB + max(map(len, sequences))*131072
    with weights.phase(model, ref, "text", reserve, check) as poll:
        result = []
        for ids in sequences:
            poll()
            tokens = torch.tensor([ids], device=weights.GPU)
            result.append(model(tokens, use_cache=False).last_hidden_state.cpu())
        return result


@torch.inference_mode()
def enhance(encoder, prompt, width, height, limit, check):
    ref = weights.selected(encoder, "text_encoder")
    width, height = dimensions(width, height)
    if not prompt.strip() or not 1 <= limit <= 1024:
        raise ValueError("Provide a prompt and a limit of 1–1024 new tokens.")
    require_cuda()
    check()
    park_inactive_models()
    weights.ram_guard(ref, check)()
    tok = tokenizer(ref)
    instruction = ("Expand the supplied image prompt into a detailed visual description for the target "
                   "resolution. Preserve the subject and quoted lettering. Return only the description.")
    content = json.dumps(dict(prompt=prompt, width=width, height=height), ensure_ascii=False)
    ids = [1, 17] + tok.encode(instruction, bos=False) + [18, 3] + tok.encode(content, bos=False, allow_special=False) + [4]
    try:
        return generate_text(ref, ids, tok, limit, check)
    finally:
        torch.cuda.empty_cache()


def generate_text(ref, ids, tok, limit, check):
    model = weights.load_cpu(ref, check, weights.ministral, True)
    reserve = 384*weights.MIB + (len(ids)+limit)*262144
    with weights.phase(model, ref, "enhancer", reserve, check) as poll:
        cache, generated = None, []
        tokens = torch.tensor([ids], device=weights.GPU)
        for _ in range(limit):
            poll()
            out = model(tokens, use_cache=True, past_key_values=cache)
            cache = out.past_key_values
            logits = F.linear(out.last_hidden_state[:, -1], model.embed_tokens.weight)
            # Detect non-finite scores before inserting the intentional -inf mask.
            # Report failure through the existing per-token readback.
            invalid = ~torch.isfinite(logits).all()
            # The only legal control token in the response is EOS.
            logits[:, :2] = -torch.inf
            logits[:, 3:1000] = -torch.inf
            tokens = logits.argmax(dim=-1, keepdim=True)
            tokens.masked_fill_(invalid, -1)
            token = tokens.item()
            if token == -1:
                raise ValueError("ERNIE Prompt Enhancer produced non-finite logits (NaN or infinity).")
            if token == 2:
                break
            generated.append(token)
            del out
    result = tok.decode(generated, trim_incomplete=True).strip()
    if not result and len(generated) == limit:
        raise ValueError("No complete text generated. Increase Max new tokens.")
    if not result:
        raise ValueError("No text generated. Select the ERNIE-Image Prompt Enhancer checkpoint.")
    return result


def statistics(path, check):
    with safe_open(str(path), framework="pt", device="cpu") as ck:
        _, keys = inspect_vae(ck, check)
        stats = []
        for key in ("bn.running_mean", "bn.running_var"):
            if key not in keys or ck.get_slice(keys[key]).get_shape()!=[128]:
                raise ValueError("Select the FLUX.2 VAE with 128 batch normalization channels.")
            value = ck.get_tensor(keys[key]).float().view(1, 128, 1, 1)
            if not torch.isfinite(value).all():
                raise ValueError("Invalid FLUX.2 VAE statistics.")
            stats.append(value)
    if (stats[1]<0).any():
        raise ValueError("Negative FLUX.2 VAE variance.")
    return stats[0], (stats[1]+1e-5).sqrt()


def vae_pass(net, ref, tensor, size, check):
    edge = 0

    def plan(resident_bytes):
        nonlocal edge
        edge = tiling.choose_tile(*size, tiling.available_vram(ref), resident_bytes)
        dims = [min(n, edge) if edge else n for n in size]
        return tiling.workspace(*dims)

    with weights.phase(net, ref, "vae_decoder", plan, check) as poll:
        if edge:
            log.info("ERNIE · VAE tile %d px", edge)
            value = tiling.tiled_forward(net, tensor, role="decoder", edge=edge, check=poll, device=weights.GPU)
        else:
            value = net(tensor.to(weights.GPU, torch.bfloat16)).float().cpu()
    if not torch.isfinite(value).all():
        raise ValueError("Non-finite FLUX.2 VAE output.")
    return value


def decode(ref, z, stats, check):
    mean, std = stats
    value = F.pixel_shuffle(z.float()*std+mean, 2)
    net = weights.load_cpu(ref, check, load_vae, "decoder")
    image = vae_pass(net, ref, value, (z.shape[3]*16, z.shape[2]*16), check)
    pixels = ((image[0]+1)*127.5).clamp(0, 255).round().byte()
    return Image.fromarray(pixels.permute(1, 2, 0).contiguous().numpy())


def schedule(steps):
    if type(steps) is not int or not 1 <= steps <= 200:
        raise ValueError("Choose 1 to 200 Euler steps.")
    # Simple schedule on the 1000-entry discrete flow table, shift 3.
    t = (torch.arange(1, 1001, dtype=torch.float32)/1000 * 1000)/1000
    table = 3*t/(1+2*t)
    indices = [999-int(i*(1000/steps)) for i in range(steps)]
    return torch.cat((table[indices], torch.zeros(1)))


def initial_noise(shape, seed):
    # Preserve the original CPU noise for 32-bit seeds. Torch CPU ignores
    # the upper bits, so use PCG64 for the rest of the 53-bit seed range.
    if seed < 2**32:
        return torch.randn(shape, generator=torch.Generator(device="cpu").manual_seed(seed))
    import numpy as np
    rng = np.random.Generator(np.random.PCG64(seed))
    return torch.from_numpy(rng.standard_normal(shape, dtype=np.float32))


def sample(model, contexts, width, height, seed, steps, cfg, check, report):
    device = weights.GPU
    dtype = torch.bfloat16
    h, w = height//16, width//16
    noise = initial_noise((1, model.spec.channels, h, w), seed)
    state = noise.to(device)
    conditions = [model.prepare(text.to(device, dtype), h, w) for text in contexts]
    timeline = schedule(steps)
    sigmas = timeline.to(device)
    for i in range(steps):
        check()
        x = state.to(dtype)
        step = model.time(sigmas[i:i+1]*1000, dtype)
        velocity = model(x, step, conditions[0]).float()
        if cfg != 1.:
            check()
            other = model(x, step, conditions[1]).float()
            velocity = other + cfg*(velocity-other)
        state.add_(velocity * (sigmas[i+1]-sigmas[i]))
        if report:
            report(.1 + .8*(i+1)/steps)
        if i == 0 or (i+1)%5 == 0 or i+1 == steps:
            log.info("ERNIE · Euler %d/%d · sigma %.4f", i+1, steps, timeline[i])
            if (i == 0 or i+1 == steps) and torch.device(device).type == "cuda":
                log.info("ERNIE · DiT · PyTorch allocated %.0f MiB · reserved %.0f MiB · CUDA free %.0f MiB",
                         torch.cuda.memory_allocated(0)/weights.MIB, torch.cuda.memory_reserved(0)/weights.MIB,
                         torch.cuda.mem_get_info(0)[0]/weights.MIB)
    check()
    if not torch.isfinite(state).all():
        raise ValueError("ERNIE produced non-finite latents.")
    return state.cpu()


def configure_attention(model, device):
    # Both kernels take [batch, heads, tokens, head_dim] after RMSNorm/RoPE.
    # Choose once per DiT, independently of checkpoint weight precision.
    device = torch.device(device)
    kernel = F.scaled_dot_product_attention
    mode = os.getenv("SPAGHUI_ERNIE_ATTENTION", "auto").strip().lower()
    if (device.type == "cuda" and mode in ("auto", "kitchen")
            and not model.training and not torch.is_grad_enabled()
            and model.spec.width // model.spec.heads <= 256):
        import comfy_kitchen as ck
        probe = getattr(ck, "int8_attention_is_available", None)
        op = getattr(ck, "int8_attention", None)
        if callable(probe) and callable(op) and probe(device):
            kernel = op
    for layer in model.layers:
        layer.self_attention.kernel = kernel
    label = "PyTorch SDPA" if kernel is F.scaled_dot_product_attention else "Comfy Kitchen INT8"
    log.info("ERNIE · Attention %s · %d blocks", label, len(model.layers))


def configure_fusion(model, device):
    # Keep the original GEMM shapes and reduction order on every checkpoint.
    if (torch.device(device).type != "cuda" or torch.is_grad_enabled() or model.training
            or os.getenv("SPAGHUI_ERNIE_FUSION", "1") == "0"):
        return None
    from .fusion import BF16Fusion
    fusion = BF16Fusion()
    count = 0
    for layer in model.layers:
        attn, mlp = layer.self_attention, layer.mlp
        projections = (attn.to_q, attn.to_k, attn.to_v, attn.to_out[0],
                       mlp.gate_proj, mlp.up_proj, mlp.linear_fc2)
        if all(type(op) is torch.nn.Linear and op.weight.dtype == torch.bfloat16
               and not op._forward_hooks and not op._forward_pre_hooks for op in projections):
            attn.fusion = mlp.fusion = layer.fusion = fusion
            count += 1
    if count:
        log.info("ERNIE · BF16 projection buffer reuse · %d blocks", count)
        return fusion
    return None


def denoise(ref, contexts, width, height, seed, steps, cfg, check):
    model = weights.load_cpu(ref, check, weights.flow)
    configure_attention(model, weights.GPU)
    fusion = configure_fusion(model, weights.GPU)
    tokens = width*height//256 + max(t.shape[1] for t in contexts)
    reserve = 384*weights.MIB + tokens*196608
    with weights.phase(model, ref, "dit", reserve, check) as poll:
        start = perf_counter()
        z = sample(model, contexts, width, height, seed, steps, cfg, poll, getattr(check, "report", None))
        log.info("ERNIE · DiT sampling · %.2f s", perf_counter()-start)
        if fusion is not None:
            log.info("ERNIE · BF16 fusion · %d calls · %d verified layouts%s",
                     fusion.calls, len(fusion.verified), " · PyTorch fallback" if fusion.disabled else "")
        return z


@torch.inference_mode()
def run(dit, encoder, vae, prompt, negative, width, height, seed, steps, cfg, turbo, check):
    dit = weights.selected(dit, "diffusion_model")
    encoder = weights.selected(encoder, "text_encoder")
    vae = weights.selected(vae, "vae")
    check()
    width, height = dimensions(width, height)
    if type(seed) is not int or not 0 <= seed <= 2**53-1 or not 1 <= cfg <= 20:
        raise ValueError("Invalid ERNIE seed or CFG.")
    if turbo:
        cfg = 1.
    schedule(steps)
    require_cuda()
    name = dit.path.name.lower()
    if (name == "ernie-image-turbo.safetensors" and not turbo or
            name in ("ernie-image.safetensors", "ernie-image-base-int8-convrot.safetensors") and turbo):
        raise ValueError("Select the matching ERNIE-Image Base or Turbo checkpoint for this node.")
    with safe_open(str(dit.path), framework="pt", device="cpu") as ck:
        weights.prefix_for(ck, ("", "model.diffusion_model.", "diffusion_model."), "layers.0.mlp.linear_fc2.weight")
        quantized = any(k.endswith(".comfy_quant") for k in ck.keys())
    begin = perf_counter()
    log.info("ERNIE-Image · %s · %s · %dx%d · %d steps · CFG %.2f · seed %d",
             "Turbo" if turbo else "Base", "INT8 ConvRot" if quantized else "BF16",
             width, height, steps, cfg, seed)
    try:
        park_inactive_models()
        stats = weights.load_cpu(vae, check, statistics)
        contexts = encode(encoder, prompt, negative, cfg, check)
        # Both stage boundaries carry CPU tensors only. Return idle slabs
        # before the next stage estimates the available device memory.
        torch.cuda.empty_cache()
        start = perf_counter()
        z = denoise(dit, contexts, width, height, seed, steps, cfg, check)
        log.info("ERNIE · DiT including load · %.2f s", perf_counter()-start)
        del contexts
        torch.cuda.empty_cache()
        check()
        result = decode(vae, z, stats, check)
        check()
        log.info("ERNIE · done · %.2f s", perf_counter()-begin)
        return result
    finally:
        torch.cuda.empty_cache()
