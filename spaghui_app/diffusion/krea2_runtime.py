"""Bounded transfers for native Krea 2 inference. DynamicVRAM owns all weights."""

import os
import sys
from contextlib import ExitStack, contextmanager
from functools import partial, wraps

import psutil
from studio_log import log

from .cache_pressure import trim_unused
from .qwen_weights import torch
from . import krea2_int8 as convrot

MIB = 1 << 20
GIB = 1 << 30


def enabled():
    return os.environ.get("SPAGHUI_KREA2_OPT", "1") != "0"


def dynamic(model):
    return model.family == "krea2" and model.memory_mode == "dynamic" and enabled()


def _ram_free(runtime, model):
    free = psutil.virtual_memory().available
    if model.ram_gib:
        free = min(free, model.ram_gib * GIB - runtime.process.memory_info().rss)
    return free


def prefer_mapped(runtime, model, name, size, workspace):
    """Reuse file-backed weights instead of copying GPU weights back to the CPU."""
    if name not in ("transformer", "text_encoder", "vae", "vae_encoder") or not dynamic(model):
        return False
    return _ram_free(runtime, model) >= size + GIB


def release_after(name):
    """Wait for the operation frame to unwind before returning unused memory to CUDA."""
    def decorate(fn):
        @wraps(fn)
        def run(runtime, models, *args, **kwargs):
            from .values import QwenCheckpoint, QwenModels

            target = models
            if isinstance(models, QwenModels):
                kind = "diffusion_model" if name == "transformer" else "vae"
                target = models.component(kind)
            if not isinstance(target, QwenCheckpoint) or target.family != "krea2":
                return fn(runtime, models, *args, **kwargs)

            completed = False
            try:
                result = fn(runtime, models, *args, **kwargs)
                completed = True
                return result
            finally:
                # This also applies to the native VAE when optimizations are off.
                # Diffusers clears temporal features on success. A cancellation
                # inside encode or tiled decode can leave tensors outside the
                # weight manager, even across a subsequent single-frame decode.
                if (not completed and name in ("vae", "vae_encoder")
                        and runtime.resident.get(name) == target.identity):
                    clear = getattr(getattr(runtime, name, None), "clear_cache", None)
                    if callable(clear):
                        clear()
                # The output is now a CPU latent or a PIL image. Keep the CPU
                # slots, adapters and prompt cache for subsequent renders.
                if (dynamic(target) and runtime.resident.get(name) == target.identity
                        and runtime.memory_modes.get(name) == "dynamic"):
                    if name in runtime.memory.models:
                        runtime.memory.offload(name)
                    else:
                        # Direct GPU loads have no CPU counterpart. Do not
                        # allocate another model-sized copy under RAM pressure.
                        runtime.release(name)
                    torch.cuda.empty_cache()
                    device = runtime.memory.device
                    free, _ = torch.cuda.mem_get_info(device)
                    log.info("Krea 2 · After %s · allocated=%.0f MiB · reserved=%.0f MiB · free=%.0f MiB",
                             name, torch.cuda.memory_allocated(device) / MIB,
                             torch.cuda.memory_reserved(device) / MIB, free / MIB)
        return run
    return decorate


def single_frame(vae, values, tiled):
    """Only the native image decoder can bypass the multi-frame feature cache."""
    if (not enabled() or values.ndim != 5 or values.shape[0] != 1 or values.shape[2] != 1
            or (vae.use_tiling if tiled is None else tiled) or vae.training or torch.is_grad_enabled()):
        return False
    from diffusers import AutoencoderKLQwenImage
    return type(vae) is AutoencoderKLQwenImage


def decode_image(vae, values):
    # For one frame all temporal slots would start empty and never be read.
    # Preserve the native post-quant convolution, decoder and output clamp.
    return torch.clamp(vae.decoder(vae.post_quant_conv(values)), -1.0, 1.0)


def _text_buffers(runtime, model, encoder, workspace):
    from .minimax_h3.transfers import _layout, _QwenSlot

    memory = runtime.memory
    base, groups = memory.models["text_encoder"]
    if (encoder.training or torch.is_grad_enabled() or len(groups) < 2
            or len(getattr(encoder, "layers", ())) != len(groups)
            or any(u.loaded or u.name != f"text_encoder.layers.{i}" for i, u in enumerate(groups))):
        return None
    plans = [_layout(u) for u in groups]
    if not all(plans):
        return None
    size = max(p[0] for p in plans)
    if not 0 < size <= 256 * MIB or _ram_free(runtime, model) < 2 * size + GIB:
        return None
    need = base.size + 2 * size + workspace + 64 * MIB
    if memory.available() < need:
        try:
            memory.trim(need)
        except ValueError:
            return None
    raw, total = torch.cuda.mem_get_info(memory.device)
    floor = min(total // 12, GIB)
    if raw < need + floor:
        torch.cuda.empty_cache()
        raw, _ = torch.cuda.mem_get_info(memory.device)
    if min(memory.available(), raw - floor) < need:
        return None
    stream = convrot.optional_stream(memory.device)
    if stream is None:
        return None
    try:
        slots = [_QwenSlot(size, memory.device, stream) for _ in range(2)]
    except (MemoryError, OSError, RuntimeError) as exc:
        if (isinstance(exc, RuntimeError) and not isinstance(exc, torch.cuda.OutOfMemoryError)
                and "pin_memory allocator" not in str(exc)):
            raise
        log.warning("Krea 2 · Text buffers unavailable (%s)", type(exc).__name__)
        return None
    stream.wait_stream(torch.cuda.current_stream(memory.device))
    if memory.available() >= base.size + workspace:
        return stream, slots, plans
    return None


def load_text(runtime, model, loader, check, scope, *, tokens=0):
    # Qwen3-VL 4B retains 37 BF16 states of 2560 elements and stacks 12
    # (245 KiB/token). Allow room for the live MLP and fixed scratch too.
    workspace = max(512 * MIB, 64 * MIB + tokens * 288 * 1024)
    name = "text_encoder"
    if model.family != "krea2" or model.memory_mode != "dynamic":
        return runtime.load_component(name, model, loader, workspace, check)
    encoder = runtime.load_component(name, model, loader, workspace, check, activate=False)
    if enabled() and name in runtime.managed_components:
        from .minimax_h3.transfers import _stream_qwen

        buffers = _text_buffers(runtime, model, encoder, workspace)
        if buffers is not None:
            memory = runtime.memory
            compute = torch.cuda.current_stream(memory.device)
            scope.enter_context(_stream_qwen(memory, name, encoder, workspace, check, buffers))
            # The shared streamer binds before local hooks. Check again after
            # those hooks, before a layer can read the slot on another stream.
            for layer in encoder.layers:
                scope.callback(convrot.guard_stream(layer, memory.device, compute, "text encoder").remove)
            return encoder
    runtime.activate_component(name, workspace, check)
    if name in runtime.managed_components:
        memory = runtime.memory
        _, groups = memory.models[name]
        # A partial, non-streamed Qwen pass visits each layer just once.
        # DynamicVRAM can otherwise fill the activation reserve with past
        # weights while the hidden states accumulate for the final stack.
        if not all(unit.loaded for unit in groups):
            by_name = {unit.name: unit for unit in groups}
            for i, layer in enumerate(getattr(encoder, "layers", ())):
                unit = by_name.get(f"text_encoder.layers.{i}")
                if unit is None:
                    continue

                def release(module, args, output, current=unit):
                    if current.loaded and not current.active:
                        current.offload()
                        memory.cache.pop(current, None)
                        memory.preferred.discard(current)

                scope.callback(layer.register_forward_hook(release, always_call=True).remove)
    return encoder


def text_lora_width(transformer, plans):
    """BF16 scratch per token for projections before the text stack collapses."""
    fusion = transformer.text_fusion
    # Layerwise blocks have one row per tapped state. After the transpose
    # the projector sees one row per hidden channel (12 and 2560 on Krea 2).
    repeats = {m: transformer.config.num_text_layers for m in fusion.layerwise_blocks.modules()}
    repeats[fusion.projector] = transformer.config.text_hidden_dim
    width = 0
    for _, patches in plans:
        for patch in patches:
            target = patch.target
            count = repeats.get(target.module)
            if count:
                width = max(width, count * (target.module.in_features + patch.rank + target.width))
    return width


_EMBEDDING_BYTES = 12 * 2560 * 2  # BF16 per conditioning token
_MIN_WORKSPACE = 512 * MIB


def _phase_sizes(rows, text_tokens):
    # Text fusion processes 12 tapped states per token. Its MLP can hold
    # three 6912-wide intermediates and three 2560-wide hidden states.
    return rows * 176 * 1024, text_tokens * 12 * (3 * 6912 + 3 * 2560) * 2


def sampling_workspace(image_tokens, positive, negative):
    # CFG keeps both BF16 embeddings alive but runs one branch at a time.
    longest = max(positive, negative)
    embeddings = (positive + negative) * _EMBEDDING_BYTES
    return max(_MIN_WORKSPACE, embeddings + max(_phase_sizes(image_tokens + longest, longest)))


def _fast_int8(device):
    # Kitchen dispatches linear projections separately from attention.
    # Its constraints test rank, dtype, device and compute capability.
    # Zero-length probes do not allocate a model or execute a kernel.
    if torch.device(device).type != "cuda" or getattr(torch.version, "hip", None):
        return False
    import comfy_kitchen as ck
    from comfy_kitchen.exceptions import BackendError
    select = getattr(getattr(ck, "registry", None), "get_capable_backend", None)
    if not callable(select) or getattr(ck.int8_linear, "__module__", None) != ck.__name__:
        return False
    kwargs = dict(x=torch.empty((0, 0), device=device, dtype=torch.bfloat16),
                  weight=torch.empty((0, 0), device=device, dtype=torch.int8),
                  weight_scale=torch.empty((0, 1), device=device, dtype=torch.float32),
                  bias=None, out_dtype=torch.bfloat16, convrot=True, convrot_groupsize=256,
                  input_act=None)
    try:
        return select("int8_linear", kwargs) in ("cuda", "triton")
    except (BackendError, TypeError):
        return False


def _fast_w4(device):
    # Packed W4 has its own dispatcher, even when linear_dtype is "int8".
    # Probe its actual signature with a valid packed width and no data.
    if torch.device(device).type != "cuda" or getattr(torch.version, "hip", None):
        return False
    import comfy_kitchen as ck
    from comfy_kitchen.exceptions import BackendError
    select = getattr(getattr(ck, "registry", None), "get_capable_backend", None)
    linear = getattr(ck, "convrot_w4a4_linear", None)
    if not callable(select) or getattr(linear, "__module__", None) != ck.__name__ + ".tensor.convrot_w4a4":
        return False
    kwargs = dict(x=torch.empty((0, 256), device=device, dtype=torch.bfloat16),
                  qweight=torch.empty((0, 128), device=device, dtype=torch.int8),
                  wscales=torch.empty((0,), device=device, dtype=torch.float32),
                  bias=None, convrot_groupsize=256, quant_group_size=64, linear_dtype="int4")
    try:
        return select("convrot_w4a4_linear", kwargs) == "cuda"
    except (BackendError, TypeError):
        return False


def _eager_scratch(rows, width):
    # Kitchen 0.2.41 eager keeps the INT32 accumulator, the BF16 parts
    # awaiting concatenation, and up to three 256 MiB FP32 scale chunks.
    # The ordinary workspace already includes the final BF16 output.
    elements = rows * width
    padded = ((rows + 31) & ~31) * ((width + 31) & ~31)
    return 4 * padded + 2 * elements + 12 * min(elements, (256 * MIB) // 4)


def _projection_scratch(layer, rows, width):
    if type(layer) is convrot.ConvRotW4A4Linear:
        # Kitchen eager unpacks activations and weights successively. Per
        # logical element it holds three half-width INT32 arrays, a full
        # INT32 stack and its INT8 conversion (6 + 4 + 1 bytes).
        return 11 * layer.in_features * max(rows, width)
    return _eager_scratch(rows, width)


def _rotation_tables(layers, fallback, device):
    """Charge each missing BF16 table once, and track its normalization scratch."""
    # For all groups through 256, both Kitchen caches combined (including
    # normalization) use less than 1 MiB of the existing allocator margin.
    groups = {(type(m), m.group_size) for _, m in layers if m.group_size > 256}
    if not groups:
        return 0, {}
    target = torch.device(device)
    if target.type == "cuda" and target.index is None and torch.cuda.is_available():
        target = torch.device("cuda", torch.cuda.current_device())

    pending, builds = {}, {}
    for kind, size in groups:
        # Kitchen 0.2.41 CUDA W4 and all INT8 paths share int8_utils.
        # Eager W4 instead builds and retains an independent table.
        module = ("comfy_kitchen.backends.eager.convrot_w4a4"
                  if kind is convrot.ConvRotW4A4Linear and kind in fallback
                  else "comfy_kitchen.tensor.int8_utils")
        # A missing module or unfamiliar cache layout counts as cold.
        # Do not import an optional backend, allocate a table or retain it.
        cache = getattr(sys.modules.get(module), "_HADAMARD_CACHE", None)
        key = (size, str(target), torch.bfloat16)
        if isinstance(cache, dict) and key in cache:
            continue  # already charged to memory_allocated on this device
        pending[module, size] = builds[kind, size] = 2 * size * size
    return sum(pending.values()), builds


def int8_workspace(transformer, rows, text_tokens, device):
    """Additional memory for ConvRot caches and concurrent Krea projections."""
    if not hasattr(transformer, "transformer_blocks"):
        return 0
    layers = [(name, layer) for name, layer in transformer.named_modules()
              if type(layer) in (convrot.ConvRotLinear, convrot.ConvRotW4A4Linear)]
    fallback = {type(layer) for _, layer in layers}
    if convrot.ConvRotLinear in fallback and _fast_int8(device):
        fallback.remove(convrot.ConvRotLinear)
    if convrot.ConvRotW4A4Linear in fallback and _fast_w4(device):
        fallback.remove(convrot.ConvRotW4A4Linear)
    tables, builds = _rotation_tables(layers, fallback, device)
    if not fallback and not builds:
        return 0

    # Normalizing a table temporarily needs a second copy, released before
    # projection scratch. Only the normalized copy survives the phase and
    # subsequent steps/CFG branches. Keep the three phase peaks separate.
    peaks = {"time": 0, "text": 0, "image": 0}
    for name, layer in layers:
        kind = type(layer)
        temporary = builds.get((kind, layer.group_size), 0)
        if kind not in fallback and not temporary:
            continue
        if name == "time_mod_proj" or name.startswith("time_embed."):
            # A single timestep still unpacks the entire eager W4 matrix.
            phase, count = "time", 1
        elif name.startswith("text_fusion.layerwise_blocks."):
            phase, count = "text", text_tokens * transformer.config.num_text_layers
        elif name.startswith(("txt_in.", "text_fusion.refiner_blocks.")):
            phase, count = "text", text_tokens
        elif name.startswith("transformer_blocks."):
            phase, count = "image", rows
        else:
            # Small input/output projections are covered by the base reserve.
            peaks["image"] = max(peaks["image"], temporary)
            continue
        scratch = _projection_scratch(layer, count, layer.out_features) if kind in fallback else 0
        peaks[phase] = max(peaks[phase], temporary, scratch)

    image = peaks["image"]
    # DynamicVRAM can make separate weights contiguous during upload. Check
    # projection compatibility now and leave storage checks to the forward pass.
    if (fallback and enabled() and convrot.enabled(transformer) and _kernel(device) is not None
            and _fusion_available(device)):
        for block in transformer.transformer_blocks:
            for first, count, width in convrot.possible_groups(block, rows):
                if type(first) in fallback:
                    image = max(image, _projection_scratch(first, count, width))
    image_base, text_base = _phase_sizes(rows, text_tokens)
    base = max(image_base, text_base)
    extra = max(image_base + image, text_base + peaks["text"]) - base
    # The timestep can reuse the activation reserve. If the minimum applies,
    # both CFG embeddings may share it. Only the longer length is known here.
    reusable = max(base, _MIN_WORKSPACE - 2 * text_tokens * _EMBEDDING_BYTES)
    return tables + max(extra, peaks["time"] - reusable)


def activation_workspace(runtime, model, workspace):
    """Retain a soft margin in automatic mode, then budget for concurrent transfers."""
    memory = runtime.memory
    if not dynamic(model) or "transformer" not in memory.models:
        return workspace
    base, groups = memory.models["transformer"]
    pending = sum(u.size for u in (base, *groups) if not u.loaded)
    free = memory.available()
    largest = max((u.size for u in groups), default=0)
    if not model.vram_gib:
        # available_vram already excludes 384 MiB. Keep up to 1/8 of
        # physical memory free in total, without raising the minimum budget.
        _, total = torch.cuda.mem_get_info(memory.device)
        extra = max(0, min(2 * GIB, total // 8) - 384 * MIB)
        room = free - workspace - largest - (0 if base.loaded else base.size)
        workspace += min(extra, max(0, room))
    if pending + workspace <= free:
        return workspace
    # Native activation already reserves one maximum-size layer.
    extra = largest + 32 * MIB
    if free < workspace + largest + extra + (0 if base.loaded else base.size):
        return workspace
    return workspace + extra


def _reserve_buffers(look, workspace):
    """Allocate both slots before activations fragment the allocator's free pool."""
    memory = look.memory
    size = look.capacity
    if not size or any(layout is None for layout in look.layouts.values()):
        return False
    need = 2 * size + workspace
    if memory.available() < need:
        return False
    raw, total = torch.cuda.mem_get_info(memory.device)
    floor = min(total // 16, GIB)
    if raw < need + floor:
        torch.cuda.empty_cache()
        raw, _ = torch.cuda.mem_get_info(memory.device)
    if raw < need + floor:
        return False
    try:
        # Allocate on the copy stream. _Lookahead waits for each consumer's
        # event before overwriting a slot, including at the next denoising step.
        with torch.cuda.stream(look.stream):
            for _ in range(2):
                buf = torch.empty(size, dtype=torch.uint8, device=memory.device)
                look.idle.append((buf, look.stream.record_event()))
                look.allocations += 1
        if memory.available() < workspace:
            look.idle.clear()
            return False
    except torch.cuda.OutOfMemoryError:
        look.idle.clear()
        return False
    return True


@contextmanager
def prefetch(runtime, model, workspace, *, pending=()):
    """Keep the activation reserve even when no second transfer slot fits."""
    memory = runtime.memory
    if (model.family != "krea2" or model.memory_mode != "dynamic"
            or "transformer" not in memory.models or torch.is_grad_enabled() or runtime.transformer.training):
        yield None
        return
    with ExitStack() as scope:
        # OPT=0 disables the transfer optimization, not the memory limit.
        look = scope.enter_context(_prefetch(runtime, workspace, pending)) if enabled() else None
        if look is None:
            # DynamicVRAM budgets for one transient layer. Its usual LRU
            # policy may keep past layers at the expense of future activations.
            _, groups = memory.models["transformer"]
            for unit in groups:
                if unit in memory.preferred or unit in pending:
                    continue
                block = runtime.transformer.get_submodule(unit.name.removeprefix("transformer."))

                def release(module, args, output, current=unit):
                    if current.loaded and not current.active:
                        current.offload()
                        memory.cache.pop(current, None)

                # DynamicVRAM.leave runs first. Identify this as a placement
                # hook so it does not invalidate cached text projections.
                handle = block.register_forward_hook(release, always_call=True)
                unit.hooks.append(handle)
                scope.callback(unit.hooks.remove, handle)
                scope.callback(handle.remove)
        yield look


@contextmanager
def _prefetch(runtime, workspace, pending):
    """Stage block i+1 while block i runs. Native hooks handle misses and cancellation."""
    memory = runtime.memory
    blocks = getattr(runtime.transformer, "transformer_blocks", ())
    _, groups = memory.models["transformer"]
    by_name = {u.name: u for u in groups}
    trunk = [by_name.get(f"transformer.transformer_blocks.{i}") for i in range(len(blocks))]
    if (not trunk or None in trunk
            or sum(not u.loaded and u not in pending for u in trunk) < 2):
        yield None
        return
    # Only a preceding image block can stage its successor. If the prefix
    # needs a native load, two extra slots would eat into activation memory.
    if any(not unit.loaded and unit not in pending for unit in groups[:groups.index(trunk[0]) + 1]):
        yield None
        return

    from .minimax_h3.transfers import _Lookahead
    stream = convrot.optional_stream(memory.device)
    if stream is None:
        yield None
        return
    compute = torch.cuda.current_stream(memory.device)
    trim_unused(torch)
    _, total = torch.cuda.mem_get_info(memory.device)
    look = _Lookahead(memory, stream, guard=min(workspace, 128 * MIB), floor=min(total // 16, GIB))
    # The first-pass uploader owns the resident prefix until its per-block
    # events fire. The two reusable streaming slots own only the tail.
    look.plan([u for u in trunk if u not in pending])
    if convrot.enabled(runtime.transformer):
        convrot.arrange_stream(look)
    if not look.capacity or memory.available() < workspace + 2 * look.capacity:
        yield None
        return
    fixed = _reserve_buffers(look, workspace)
    if not fixed and look.allocations:
        torch.cuda.empty_cache()
    if fixed:
        # Only reuse already allocated storage. The dynamic path keeps its
        # driver floor for any new allocation. No growth is allowed here.
        look.floor = 0
    look.fixed = fixed
    with ExitStack() as scope:
        def cleanup():
            for unit in tuple(look.busy):
                look.retire(unit)
            look.idle.clear()

        scope.callback(cleanup)

        # _Lookahead waits and records buffer use on the staging caller's
        # compute stream. A later consumer must use that same stream.
        def check_stream(module, args):
            if torch.cuda.current_stream(memory.device) != compute:
                raise RuntimeError("Krea 2 prefetch requires the original CUDA compute stream.")

        for i, (block, unit) in enumerate(zip(blocks, trunk)):
            if i + 1 < len(trunk) and trunk[i + 1] in look.layouts:
                def after(module, args, output, nxt=trunk[i + 1]):
                    if look.stream is not None and not nxt.loaded:
                        check_stream(module, args)
                        if fixed:
                            layout = look.layouts.get(nxt)
                            if layout is None or not any(buf.numel() >= layout[0] for buf, _ in look.idle):
                                look.other_skips += 1
                                return
                        look.load_next(nxt, look.observe())
                scope.callback(block.register_forward_hook(after, prepend=True).remove)
            if unit in look.layouts:
                scope.callback(block.register_forward_pre_hook(check_stream, prepend=True).remove)
                scope.callback(convrot.guard_stream(block, memory.device, compute, "prefetch").remove)
                def release(module, args, output, current=unit):
                    if output is not None:
                        # The reuse event must be recorded on the stream that read the slot.
                        check_stream(module, args)
                    look.retire(current)
                scope.callback(block.register_forward_hook(release, always_call=True).remove)
        yield look


def _unsupported(exc):
    # Do not retry an OOM, illegal access or an asynchronous CUDA failure.
    if isinstance(exc, (ValueError, TypeError, NotImplementedError)):
        return True
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return False
    from comfy_kitchen.exceptions import BackendError
    return isinstance(exc, BackendError)


def _rope_fp32(x, angles):
    # FP32 tables promote both products without two full-size upcasts.
    # Round each product independently, then reuse the private BF16
    # rotation buffer for the final cast. Never write into Q or K.
    cos, sin = angles
    real, imag = x.unflatten(-1, (-1, 2)).unbind(-1)
    rotated = torch.stack((-imag, real), dim=-1).flatten(-2)
    return torch.add(x * cos[None, :, None, :], rotated * sin[None, :, None, :], out=rotated)


class _Fusions:
    """Group compatible projections without changing the block arithmetic."""

    def __init__(self):
        self.projections = None
        self.rope_ok = None
        self.rope_calls = 0
        self.rotation = None
        self.pointwise = None
        self.direct_rope = False
        self.tiles = None
        self.lookup = None

    def rotate(self, x, angles, native):
        if (self.rope_ok is False or x.dtype != torch.bfloat16 or x.ndim != 4
                or x.size(-1) % 2 or not isinstance(angles, (tuple, list)) or len(angles) != 2
                or any(t.dtype != torch.float32 or t.device != x.device
                       or t.shape != (x.size(1), x.size(3)) for t in angles)):
            return native(x, angles, sequence_dim=1)
        if self.rotation is not None:
            result = self.rotation.run(x, angles, native)
            if result is not None:
                return result
        if self.rope_ok is None:
            # A first-use equality probe synchronizes the device.
            if x.is_cuda:
                with torch.cuda.device(x.device):
                    if torch.cuda.is_current_stream_capturing():
                        return native(x, angles, sequence_dim=1)
            # Compare one head across all positions once per sampling run.
            probe = x[:1, :, :1, :]
            self.rope_ok = torch.equal(_rope_fp32(probe, angles), native(probe, angles, sequence_dim=1))
            if not self.rope_ok:
                log.warning("Krea 2 · RoPE check failed · using native rotation")
                return native(x, angles, sequence_dim=1)
        self.rope_calls += 1
        return _rope_fp32(x, angles)

    def project(self, fn, *args):
        try:
            return fn(*args)
        except (TypeError, ValueError, RuntimeError) as exc:
            if not _unsupported(exc):
                raise
            log.warning("Krea 2 · Using individual ConvRot projections (%s)", exc)
            self.projections = None
            return None

    def feed_forward(self, ff, hidden_states):
        # Keep the normal down projection with its BF16 rounding.
        if self.projections is not None and not torch.is_grad_enabled():
            hidden = self.project(self.projections.gate_up_activation, ff, hidden_states)
            if hidden is not None:
                return ff.down(hidden)
        return type(ff).forward(ff, hidden_states)


def _fusion_available(device):
    if (torch.device(device).type != "cuda" or os.getenv("SPAGHUI_KREA2_FUSION", "1") == "0"
            or getattr(torch.version, "hip", None)):
        return False
    import comfy_kitchen as ck
    available = getattr(getattr(ck, "registry", None), "is_available", None)
    return callable(available) and available("cuda")


def _fusions(device):
    if not _fusion_available(device):
        return None
    fusion = _Fusions()
    if os.getenv("SPAGHUI_KREA2_CUDA_ROPE", "1") != "0":
        from .krea2_rope import Rotation
        fusion.rotation = Rotation()
        fusion.direct_rope = os.getenv("SPAGHUI_KREA2_DIRECT_ROPE", "1") != "0"
    if os.getenv("SPAGHUI_KREA2_LOOKUP", "1") != "0":
        from .krea2_lookup import Lookup
        fusion.lookup = Lookup()
    if os.getenv("SPAGHUI_KREA2_POINTWISE", "1") != "0":
        from .krea2_pointwise import Pointwise
        fusion.pointwise = Pointwise()
    mode = os.getenv("SPAGHUI_KREA2_RMS_TILES", "1")
    if mode in ("1", "rope", "mod") and torch.cuda.is_available():
        from .krea2_tiles import RMSTiles
        props = torch.cuda.get_device_properties(device)
        l2 = getattr(props, "L2_cache_size", 0) or getattr(props, "l2_cache_size", 0) or 0
        if l2 >= 16 * MIB:
            fusion.tiles = RMSTiles(l2)
            if fusion.direct_rope and mode != "mod":
                fusion.rotation.tiles = fusion.tiles
            if fusion.pointwise and mode != "rope":
                fusion.pointwise.tiles = fusion.tiles
    return fusion


class _GroupedAttention:
    """Krea 2 image blocks only. Keep the 12 KV heads compact for 48 query heads."""

    def __init__(self, original, kernel, fusion=None, group_limit=4):
        self.group_limit = group_limit
        self.fusion = fusion
        self.original = original
        self.kernel = kernel

    def __call__(self, attn, hidden_states, attention_mask=None, image_rotary_emb=None):
        if (self.kernel is None or attention_mask is not None or torch.is_grad_enabled()
                or convrot.global_hooks()):
            return self.original(attn, hidden_states, attention_mask, image_rotary_emb)
        from diffusers.models.embeddings import apply_rotary_emb

        def split(proj, heads):
            return proj(hidden_states).unflatten(-1, (heads, attn.head_dim))

        grouped = None
        if self.fusion and self.fusion.projections:
            grouped = self.fusion.project(self.fusion.projections.attention, attn, hidden_states,
                                          self.group_limit)
        if grouped is None:
            query = split(attn.to_q, attn.num_heads)
            key = split(attn.to_k, attn.num_kv_heads)
            value = split(attn.to_v, attn.num_kv_heads)
        else:
            query = grouped[0].unflatten(-1, (attn.num_heads, attn.head_dim))
            key = grouped[1].unflatten(-1, (attn.num_kv_heads, attn.head_dim))
            value = grouped[2].unflatten(-1, (attn.num_kv_heads, attn.head_dim))
        # Match Diffusers' Q, K, V, gate, norm_q, norm_k call order for hooks.
        gate = grouped[3] if grouped is not None and len(grouped) == 4 else attn.to_gate(hidden_states)
        del grouped
        if (image_rotary_emb is not None and self.fusion and self.fusion.direct_rope
                and self.fusion.rotation is not None
                and convrot._plain(attn.norm_q) and convrot._plain(attn.norm_k)):
            # An instrumented norm_k can alter the shared angle tables.
            # Finish Q early only when both normalizations are unmodified.
            rotate = self.fusion.rotation.norm_rotate
            query = rotate(attn.norm_q, query, image_rotary_emb, apply_rotary_emb)
            key = rotate(attn.norm_k, key, image_rotary_emb, apply_rotary_emb)
        else:
            query, key = attn.norm_q(query), attn.norm_k(key)
            if image_rotary_emb is not None:
                if self.fusion:
                    query = self.fusion.rotate(query, image_rotary_emb, apply_rotary_emb)
                    key = self.fusion.rotate(key, image_rotary_emb, apply_rotary_emb)
                else:
                    query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
                    key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)
        try:
            result = self.kernel(query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2))
        except (ValueError, TypeError, RuntimeError) as exc:
            if not _unsupported(exc):
                raise
            log.warning("Krea 2 · Native attention for this block (%s)", exc)
            self.kernel = None
        if self.kernel is None:
            # Finish this pass using the same Diffusers dispatch as Krea2AttnProcessor.
            # Re-entering the processor would run projection hooks a second time.
            from diffusers.models.attention_dispatch import dispatch_attention_fn

            groups = attn.num_heads // attn.num_kv_heads
            if groups > 1:
                key = key.repeat_interleave(groups, dim=2)
                value = value.repeat_interleave(groups, dim=2)
            result = dispatch_attention_fn(query, key, value).transpose(1, 2)
        del query, key, value
        if self.fusion:
            # Multiply directly in BSHD order, avoiding a full BHSD transpose copy.
            lookup = self.fusion.lookup
            gated = None
            if (lookup and not lookup.disabled and attn.head_dim == 128 and gate.is_cuda
                    and gate.ndim == 3 and gate.size(0) == 1 and gate.dtype == torch.bfloat16):
                gated = torch.empty_like(gate, memory_format=torch.contiguous_format)
                if not lookup.run(gate[0], result, gated[0], sigmoid=True):
                    gated = None
            if gated is None:
                gated = gate.sigmoid()
                gated.unflatten(-1, (attn.num_heads, attn.head_dim)).mul_(result.transpose(1, 2))
            del result, gate
            return attn.to_out[0](gated)
        projected = result.transpose(1, 2).flatten(2, 3)
        return attn.to_out[0](projected * torch.sigmoid(gate))


def _kernel(device):
    if torch.device(device).type != "cuda":
        return None
    try:
        import comfy_kitchen as ck
    except (ImportError, OSError):
        return None
    probe = getattr(ck, "int8_attention_is_available", None)
    op = getattr(ck, "int8_attention", None)
    if callable(probe) and callable(op) and probe(torch.device(device)):
        return op
    return None


@contextmanager
def attention(model, device):
    # Only ConvRot checkpoints opt into INT8 attention automatically.
    # Other checkpoints retain their original precision unless explicitly requested.
    mode = os.getenv("SPAGHUI_KREA2_ATTENTION", "auto").lower()
    if (not enabled() or convrot.global_hooks() or mode not in ("auto", "kitchen")
            or model.training or torch.is_grad_enabled()
            or (mode == "auto" and convrot.precision(model) is None)):
        yield
        return
    kernel = _kernel(device)
    fusion = _fusions(device) if kernel is not None and convrot.enabled(model) else None
    if fusion:
        import comfy_kitchen as ck
        fusion.projections = convrot.Projections(ck)
    with ExitStack() as scope:
        count = 0
        if fusion and fusion.lookup:
            scope.callback(fusion.lookup.close)
            fusion.projections.lookup = fusion.lookup
        if kernel is not None:
            from diffusers.models.transformers.transformer_krea2 import (
                Krea2AttnProcessor, Krea2SwiGLU, Krea2TransformerBlock,
            )
            for block in model.transformer_blocks:
                layer = block.attn
                original = layer.processor
                if (type(original) is not Krea2AttnProcessor or original._parallel_config is not None
                        or original._attention_backend is not None or layer.head_dim > 256
                        or layer.num_heads % layer.num_kv_heads):
                    continue
                scope.callback(layer.set_processor, original)
                # A hook may remove itself during sampling. Never expand a group
                # beyond its initial budget, even if it becomes eligible later.
                limit = len(convrot.attention_layers(layer)) if fusion else 0
                layer.set_processor(_GroupedAttention(original, kernel, fusion, limit))
                # Keep Module.__call__ and its DynamicVRAM hooks intact.
                if (fusion and fusion.pointwise and type(block) is Krea2TransformerBlock
                        and "forward" not in vars(block) and not hasattr(block, "_spagh_lora")):
                    block.forward = partial(fusion.pointwise.block, block)
                    scope.callback(delattr, block, "forward")
                ff = getattr(block, "ff", None)
                if fusion and type(ff) is Krea2SwiGLU and convrot.pair_eligible(ff):
                    ff.forward = partial(fusion.feed_forward, ff)
                    scope.callback(delattr, ff, "forward")
                count += 1
        if count:
            log.info("Krea 2 · Attention Comfy Kitchen INT8 · %d blocks", count)
        else:
            log.info("Krea 2 · Kitchen attention unavailable · using native attention")
        yield
        if count and fusion and fusion.rotation and fusion.rotation.calls:
            log.info("Krea 2 · CUDA RoPE FP32 · calls=%d · verified shapes=%d · direct=%d",
                     fusion.rotation.calls, len(fusion.rotation.checked), fusion.rotation.direct_calls)
        if count and fusion and fusion.tiles:
            tiles = fusion.tiles
            log.info("Krea 2 · Tiled RMS · RoPE=%d · modulation=%d · strips=%d · L2=%.0f MiB",
                     tiles.rotations, tiles.modulations, tiles.strips, tiles.l2_bytes / MIB)
        if count and fusion and fusion.lookup:
            table = fusion.lookup
            log.info("Krea 2 · CUDA BF16 tables · SiLU=%d · sigmoid=%d · verified shapes=%d",
                     table.silu_calls, table.sigmoid_calls, len(table.checked))
        if count and fusion and fusion.rope_calls:
            log.info("Krea 2 · RoPE FP32 · first head check OK · calls=%d", fusion.rope_calls)
        if count and fusion and fusion.pointwise:
            ops = fusion.pointwise
            log.info("Krea 2 · CUDA pointwise · modulation=%d · residual=%d · verified shapes=%d",
                     ops.modulations, ops.residuals, len(ops.checked))
        if count and fusion and fusion.projections:
            p = fusion.projections
            log.info("Krea 2 · ConvRot %s · QKV=%d · gate=%d · gate_up=%d · native RMS · BF16 rounding",
                     convrot.precision(model), p.qkv, p.gates, p.gate_up)
