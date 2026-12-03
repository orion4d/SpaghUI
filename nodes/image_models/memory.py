"""Memory admission and scoped diagnostics for local image pipelines."""
from contextlib import contextmanager
from functools import wraps
from time import perf_counter

import torch

from studio_log import log

GIB = 2 ** 30


def model_bytes(models):
    """Count packed storage, including buffers, without expanding quantized weights."""
    storages = {}
    for model in models:
        for tensor in (*model.parameters(), *model.buffers()):
            if tensor.is_meta:
                continue
            storage = tensor.untyped_storage()
            storages[(tensor.device, storage._cdata)] = storage.nbytes()
    return sum(storages.values())


def memory_mode(requested, weight_bytes, free_bytes, *, reserve=3 * GIB):
    # A model fitting by itself is insufficient: attention, KV caches and VAE
    # activations also need device memory. Never rely on Windows shared GPU RAM.
    if requested == "resident" and weight_bytes + reserve > free_bytes:
        return "offload"
    return requested


def configure(pipe, requested, family):
    components = (pipe.transformer, pipe.text_encoder, pipe.vae)
    size = model_bytes(components)
    free, _ = torch.cuda.mem_get_info()
    selected = memory_mode(requested, size, free)
    if selected != requested:
        log.warning(
            "%s · Full GPU needs %.1f GiB of weights plus working memory; "
            "%.1f GiB free. Using CPU offload to avoid GPU memory paging.",
            family, size / GIB, free / GIB,
        )
    else:
        log.info("%s · %s · %.1f GiB of packed weights · %.1f GiB VRAM free",
                 family, "CPU offload" if selected == "offload" else "Full GPU",
                 size / GIB, free / GIB)
    if selected == "offload":
        pipe.enable_model_cpu_offload(device="cuda")
    else:
        pipe.to("cuda")
    pipe._spaghui_memory = selected


def offload_except(pipe, active):
    """Edit runs text -> VAE encode -> transformer -> VAE decode."""
    moved = False
    for name in ("text_encoder", "transformer", "vae"):
        if name == active:
            continue
        model = getattr(pipe, name)
        if any(tensor.device.type == "cuda" for tensor in (*model.parameters(), *model.buffers())):
            model.to("cpu")
            moved = True
    if moved:
        torch.cuda.empty_cache()


@contextmanager
def inference_stages(pipe, family, checkpoint):
    """Keep edits within one component's residency and restore every temporary hook."""
    patched = []
    handles = []
    first_step = True
    offload = getattr(pipe, "_spaghui_memory", None) == "offload"

    def stage(owner, name, label, active):
        original = getattr(owner, name, None)
        if original is None:
            return
        had_instance_value = name in vars(owner)
        instance_value = vars(owner).get(name)

        @wraps(original)
        def wrapped(*args, **kwargs):
            checkpoint()
            if offload and family == "qwen21":
                offload_except(pipe, active)
            log.info("%s · %s", family, label)
            start = perf_counter()
            result = original(*args, **kwargs)
            torch.cuda.synchronize()
            log.info("%s · %s finished in %.2f s", family, label, perf_counter() - start)
            checkpoint()
            return result

        setattr(owner, name, wrapped)
        patched.append((owner, name, had_instance_value, instance_value))

    def before_denoising(module, args):
        nonlocal first_step
        checkpoint()
        if first_step:
            if offload and family == "qwen21":
                offload_except(pipe, "transformer")
            log.info("%s · Denoising", family)
            first_step = False

    def before_block(module, args):
        checkpoint()

    try:
        stage(pipe, "encode_prompt", "Encoding prompt and references", "text_encoder")
        stage(pipe, "prepare_latents", "Preparing image latents", "vae")
        stage(pipe.vae, "decode", "Decoding image", "vae")
        handles.append(pipe.transformer.register_forward_pre_hook(before_denoising))
        # Stop between expensive blocks rather than waiting for an entire step.
        roots = [getattr(pipe.transformer, "transformer_blocks", ())]
        text = pipe.text_encoder
        model = getattr(text, "model", text)
        language = getattr(model, "language_model", model)
        roots.append(getattr(language, "layers", ()))
        visual = getattr(model, "visual", getattr(text, "visual", None))
        roots.append(getattr(visual, "blocks", ()))
        for blocks in roots:
            for block in blocks:
                handles.append(block.register_forward_pre_hook(before_block))
        yield
    finally:
        for handle in handles:
            handle.remove()
        for owner, name, had_value, value in reversed(patched):
            if had_value:
                setattr(owner, name, value)
            else:
                delattr(owner, name)
