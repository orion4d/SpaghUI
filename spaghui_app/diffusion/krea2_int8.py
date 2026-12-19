"""Group compatible Krea 2 ConvRot projections in their existing GPU allocation."""

import os
from contextlib import ExitStack, contextmanager
from copy import copy
from functools import partial

from .convrot import ConvRotLinear, ConvRotW4A4Linear
from .dynamic_vram import Unit
from .qwen_weights import torch

PAIR_BYTES = 256 << 20


def precision(model):
    # Mixed W4A4 files can also contain individual INT8 projections.
    types = {type(m) for m in model.transformer_blocks.modules()}
    if ConvRotW4A4Linear in types:
        return "INT4"
    if ConvRotLinear in types:
        return "INT8"
    return None


def enabled(model):
    if (torch.is_grad_enabled()
            or os.getenv("SPAGHUI_KREA2_FUSION", "1") == "0"
            or os.getenv("SPAGHUI_KREA2_ATTENTION", "auto").lower() not in ("auto", "kitchen")
            or model.training or not hasattr(model, "transformer_blocks")):
        return False
    kind = precision(model)
    return kind is not None and os.getenv(f"SPAGHUI_KREA2_{kind}", "1") != "0"


def global_hooks():
    hooks = torch.nn.modules.module
    return bool(hooks._global_forward_hooks or hooks._global_forward_pre_hooks)


def _plain(module):
    return not (global_hooks() or module.training or module._forward_hooks or module._forward_pre_hooks
                or "forward" in vars(module) or hasattr(module, "_spagh_lora"))


def _linear(layer):
    return type(layer) in (ConvRotLinear, ConvRotW4A4Linear) and layer.bias is None and _plain(layer)


def _layout(unit):
    # Plan using the same alignment and tied-tensor rules as DynamicVRAM
    # lookahead. Group weights and row scales separately, in projection order.
    from diffusers.models.transformers.transformer_krea2 import Krea2TransformerBlock
    from .minimax_h3.transfers import _layout as layout

    block = next((s.module for s in unit.slots if type(s.module) is Krea2TransformerBlock), None)
    if block is None or not all(hasattr(block.ff, name) for name in ("gate", "up", "down")):
        return None
    a = block.attn
    sequence = (a.to_q, a.to_k, a.to_v, a.to_gate, block.ff.gate, block.ff.up)
    ranks = {id(m): i for i, m in enumerate(sequence) if _linear(m)}

    def order(slot):
        rank = ranks.get(id(slot.module))
        if rank is None or slot.name not in ("weight", "scale"):
            return 2, 0
        return int(slot.name == "scale"), rank

    view = copy(unit)
    view.slots = sorted(unit.slots, key=order)
    return layout(view)


def _upload(unit, plan, device):
    # Keep CPU slots mapped. Publish all views together after a successful copy.
    size, offsets = plan
    try:
        storage = torch.empty(size, dtype=torch.uint8, device=device)
    except torch.cuda.OutOfMemoryError:
        storage = None
    if storage is None:
        return Unit.load(unit, device)
    _bind(unit, _views(unit, offsets, storage))


def _views(unit, offsets, storage):
    copies = {}
    for slot in unit.slots:
        src = slot.cpu
        if id(src) in copies:
            continue
        dest = storage.narrow(0, offsets[id(src)], src.nbytes).view(src.dtype).view(src.shape)
        dest.copy_(src, non_blocking=True)
        if slot.parameter:
            dest = torch.nn.Parameter(dest, requires_grad=False)
        copies[id(src)] = dest
    return copies


def _bind(unit, copies):
    for slot in unit.slots:
        slot.assign(copies[id(slot.cpu)])
    unit.loaded = True


def _stage(stream, unit, offsets, storage):
    # Only the sampler thread may publish tensors or modify DynamicVRAM.
    # This worker reads file-backed CPU weights into the final allocation.
    with torch.inference_mode(), torch.cuda.device(storage.device), torch.cuda.stream(stream):
        copies = _views(unit, offsets, storage)
        return copies, stream.record_event()


def optional_stream(device):
    """Fall back only if an extra CUDA stream is unsupported or cannot fit."""
    try:
        return torch.cuda.Stream(device=device)
    except (MemoryError, torch.cuda.OutOfMemoryError, NotImplementedError):
        return None
    except RuntimeError as exc:
        # A previous asynchronous failure can surface at stream creation.
        if str(exc) not in ("unavailable", "torch.cuda.Stream requires CUDA support",
                            "Tried to instantiate dummy base class Stream"):
            raise
        return None


def guard_stream(block, device, compute, operation):
    """Check the consumer after existing local pre-hooks, including on later steps."""
    def check(module, args):
        if torch.cuda.current_stream(device) != compute:
            raise RuntimeError(f"Krea 2 {operation} requires the original CUDA compute stream.")

    return block.register_forward_pre_hook(check)


def start_overlap(runtime, model, workspace, check, scope):
    """Return the units reserved for concurrent upload, or an empty result."""
    from concurrent.futures import ThreadPoolExecutor
    from time import perf_counter
    from studio_log import log

    memory = runtime.memory
    if (scope is None or os.getenv("SPAGHUI_KREA2_OVERLAP", "1") == "0"
            or model.family != "krea2" or model.memory_mode != "dynamic"
            or "transformer" not in memory.models or torch.device(memory.device).type != "cuda"
            or getattr(torch.version, "hip", None) or not enabled(runtime.transformer)):
        return False

    kind = precision(runtime.transformer)
    base, groups = memory.models["transformer"]
    units = (base, *groups)
    if any(type(u) is not Unit or u.loaded or u.active or "load" in vars(u) for u in units):
        return False
    # Keep the existing activation margin, including any explicit user budget.
    # There is no second GPU copy and no model-sized pinned CPU allocation.
    total = sum(u.size for u in units)
    raw, physical = torch.cuda.mem_get_info(memory.device)
    free = memory.available()
    if kind == "INT4":
        if total + workspace + (128 << 20) > min(free, raw - min(physical // 16, 1 << 30)):
            return False
    elif (kind != "INT8" or total + workspace <= free or global_hooks()
          or os.getenv("SPAGHUI_KREA2_INT8_OVERLAP", "1") == "0"):
        # Leave full-fit INT8 models on the standard residency path.
        return False
    by_name = {u.name: u for u in groups}
    plans = {}
    for i, block in enumerate(runtime.transformer.transformer_blocks):
        unit = by_name.get(f"transformer.transformer_blocks.{i}")
        plan = _layout(unit) if unit is not None else None
        if not plan or plan[0] != unit.size:
            return False
        plans[unit] = (block, plan[1])
    trunk = tuple(plans)
    if len(trunk) < 2:
        return False
    if kind == "INT8":
        # Match DynamicVRAM.activate's prefix limit, including its extra
        # transfer slot. Never reserve a block in both upload schedules.
        if tuple(groups[-len(trunk):]) != trunk:
            return False
        largest = max(u.size for u in groups)
        shared = total - sum(u.size for u in trunk)
        room = min(free - largest, raw - (128 << 20)) - workspace - shared
        for i, unit in enumerate(trunk):
            room -= unit.size
            if room < 0:
                if i < 2 or len(trunk) - i < 2:
                    return False
                plans = {u: plans[u] for u in trunk[:i]}
                break
        workspace += largest
        total = shared + sum(u.size for u in plans)

    stream = optional_stream(memory.device)
    if stream is None:
        return False

    memory.end()
    memory.current, memory.check = "transformer", check
    memory.preferred = set()
    base.active = 1
    for unit in units:
        if unit not in trunk:
            check()
            memory.ensure(unit, workspace)
            if unit.loaded:
                memory.preferred.add(unit)

    # Allocate the resident prefix before dispatch. Fall back before any
    # hooks are installed if the allocator cannot fit that prefix.
    buffers = {}
    try:
        for unit in plans:
            check()
            if memory.available() < workspace + unit.size:
                return False
            buffers[unit] = torch.empty(unit.size, dtype=torch.uint8, device=memory.device)
    except torch.cuda.OutOfMemoryError:
        return False
    if memory.available() < workspace:
        return False

    compute = torch.cuda.current_stream(memory.device)
    stream.wait_stream(compute)
    jobs = {}
    handles = {}
    try:
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="krea2-upload")
    except (OSError, RuntimeError) as exc:
        log.warning("Krea 2 · Synchronous %s upload · worker unavailable (%s)", kind, exc)
        return False
    waited = 0.0

    def close(exc_type, exc, traceback):
        for handle in handles.values():
            handle.remove()
        pool.shutdown(wait=True, cancel_futures=True)
        # A cancellation can bypass a failed upload's result(). Preserve the
        # original error and report any concurrent worker faults separately.
        failure = None
        try:
            stream.synchronize()
        finally:
            for unit, job in jobs.items():
                error = None if job.cancelled() else job.exception()
                if error is not None:
                    log.error("Krea 2 · %s upload failed · %s · %r", kind, unit.name, error)
                    if failure is None:
                        failure = error
            jobs.clear()
        if exc is None and failure is not None:
            raise failure

    def before(unit, module, args):
        nonlocal waited
        # The shared weights and resident allocations belong to this stream.
        # Never publish a block after waiting on a different consumer's stream.
        if torch.cuda.current_stream(memory.device) != compute:
            raise RuntimeError("Krea 2 upload requires the original CUDA compute stream.")
        start = perf_counter()
        copies, ready = jobs.pop(unit).result()
        waited += perf_counter() - start
        compute.wait_event(ready)
        _bind(unit, copies)
        memory.cache[unit] = None
        memory.preferred.add(unit)
        handles.pop(unit).remove()
        if not jobs:
            log.info("Krea 2 · %s upload · blocks=%d · CPU wait=%.3fs", kind, len(plans), waited)

    # ThreadPoolExecutor starts its worker lazily on submit. Drain any queued
    # copies and remove hooks before handing back to synchronous activation.
    with ExitStack() as pending:
        pending.push(close)
        for unit, (block, offsets) in plans.items():
            storage = buffers.pop(unit)
            storage.record_stream(stream)
            try:
                jobs[unit] = pool.submit(_stage, stream, unit, offsets, storage)
            except (OSError, RuntimeError) as exc:
                log.warning("Krea 2 · Synchronous %s upload · cannot queue worker (%s)", kind, exc)
                # close() also checks earlier transfers before falling back.
                return False
            # Bind before the existing DynamicVRAM hook checks residency.
            handles[unit] = block.register_forward_pre_hook(partial(before, unit), prepend=True)
            pending.callback(guard_stream(block, memory.device, compute, "upload").remove)
        scope.enter_context(pending.pop_all())
    log.info("Krea 2 · %s overlap · %.0f MiB reserved · %d/%d blocks",
             kind, total / (1 << 20), len(plans), len(trunk))
    return frozenset(plans)


@contextmanager
def packed_loading(runtime, model):
    memory = runtime.memory
    if (model.family != "krea2" or "transformer" not in memory.models
            or not enabled(runtime.transformer)):
        yield
        return
    with ExitStack() as cleanup:
        for unit in memory.models["transformer"][1]:
            if (type(unit) is not Unit or unit.loaded or "load" in vars(unit)
                    or not unit.name.startswith("transformer.transformer_blocks.")):
                continue
            plan = _layout(unit)
            if plan and plan[0] == unit.size:
                unit.load = partial(_upload, unit, plan)
                cleanup.callback(delattr, unit, "load")
        yield


def arrange_stream(look):
    for unit, existing in look.layouts.items():
        if existing:
            plan = _layout(unit)
            if plan and plan[0] == existing[0]:
                look.layouts[unit] = plan


def _joined(tensors):
    # The original module views are authoritative, even after an eviction.
    # Never span a gap or retain a reference to a recycled lookahead slot.
    first = tensors[0]
    start = first.storage_offset()
    offset = start
    base = first.untyped_storage().data_ptr()
    for t in tensors:
        if (not t.is_contiguous() or t.dtype != first.dtype or t.device != first.device
                or t.shape[1:] != first.shape[1:] or t.storage_offset() != offset
                or t.untyped_storage().data_ptr() != base):
            return None
        offset += t.numel()
    return first.as_strided((sum(t.shape[0] for t in tensors), *first.shape[1:]), first.stride(), start)


def _compatible(layers):
    first = layers[0]
    if not all(type(m) is type(first) and _linear(m) and m.group_size == first.group_size
               and m.in_features == first.in_features for m in layers):
        return False
    return type(first) is not ConvRotW4A4Linear or all(
        m.quant_group_size == first.quant_group_size and m.linear_dtype == first.linear_dtype
        for m in layers[1:])


def _pair_compatible(ff):
    # The sampler has already installed its own ff.forward during execution.
    return (not ff.training and not ff._forward_hooks and not ff._forward_pre_hooks
            and not hasattr(ff, "_spagh_lora") and _linear(ff.down) and _linear(ff.gate) and _linear(ff.up)
            and ff.up.out_features == ff.gate.out_features == ff.down.in_features)


def attention_layers(attn):
    qkv = (attn.to_q, attn.to_k, attn.to_v)
    if not _compatible(qkv):
        return ()
    layers = (*qkv, attn.to_gate)
    return layers if _compatible(layers) else qkv


def pair_eligible(ff):
    return _plain(ff) and _pair_compatible(ff) and _compatible((ff.gate, ff.up))


def possible_groups(block, rows):
    """Yield the largest eligible attention and FF calls before GPU placement."""
    layers = attention_layers(block.attn)
    if layers:
        yield layers[0], rows, sum(layer.out_features for layer in layers)

    ff = block.ff
    if not pair_eligible(ff):
        return
    width = ff.gate.out_features + ff.up.out_features
    yield ff.gate, min(rows, max(1, PAIR_BYTES // (2 * width))), width


def _group(layers):
    if not _compatible(layers):
        return None
    weights = _joined([m.weight for m in layers])
    scales = _joined([m.scale for m in layers])
    if weights is None or scales is None:
        return None
    return weights, scales, layers[0].group_size


def _silu_into(dest, left, right):
    # Keep both BF16 rounding points, without another full activation copy.
    torch.ops.aten.silu.out(left, out=dest)
    dest.mul_(right)


class Projections:
    """No activation or weight is kept between calls."""

    def __init__(self, ck):
        self.linear = ck.int8_linear
        self.w4 = getattr(ck, "convrot_w4a4_linear", None)
        self.lookup = None
        self.slices = 0
        self.qkv = self.gates = self.gate_up = 0

    def _project(self, x, first, group):
        weights, scales, gs = group
        if type(first) is ConvRotW4A4Linear:
            if self.w4 is None:
                raise NotImplementedError("Kitchen W4A4 unavailable")
            return self.w4(x.contiguous(), weights, scales, convrot_groupsize=gs,
                           quant_group_size=first.quant_group_size, linear_dtype=first.linear_dtype)
        return self.linear(x, weights, scales, out_dtype=x.dtype, convrot=True, convrot_groupsize=gs)

    def attention(self, attn, x, limit=4):
        if x.dtype != torch.bfloat16 or x.ndim != 3 or x.shape[0] != 1:
            return None
        if limit < 3:
            return None
        layers = (attn.to_q, attn.to_k, attn.to_v, attn.to_gate)[:limit]
        group = _group(layers)
        if group is None and len(layers) == 4:
            layers = layers[:3]
            group = _group(layers)
        if group is None:
            return None
        result = self._project(x[0], layers[0], group)
        parts = result.unsqueeze(0).split([m.out_features for m in layers], dim=-1)
        self.qkv += 1
        self.gates += int(len(parts) == 4)
        return parts

    def gate_up_activation(self, ff, x):
        if (x.ndim != 3 or x.shape[0] != 1 or x.shape[1] == 0 or x.dtype != torch.bfloat16
                or not _pair_compatible(ff)):
            return None
        group = _group((ff.gate, ff.up))
        if group is None:
            return None
        # Bound the paired projection without splitting the down projection.
        limit = max(1, PAIR_BYTES // (group[0].shape[0] * x.element_size()))
        rows = x.shape[1]
        # Kitchen can switch W4A4 to W4A8 for 1–8 rows on some CUDA devices.
        # Balance only the last two slices, keeping both above that threshold.
        w4 = x.is_cuda and type(ff.gate) is ConvRotW4A4Linear and ff.gate.linear_dtype == "int4"
        if w4 and rows > limit and limit < 17:
            return None
        output = x.new_empty((rows, ff.down.in_features)) if rows > limit else None
        start = 0
        while start < rows:
            end = start + limit
            if w4 and 0 < rows - end <= 8:
                end = (rows + start) // 2
            pair = self._project(x[0, start:end], ff.gate, group)
            left, right = pair.chunk(2, dim=-1)
            self.slices += 1
            if output is None and (self.lookup is None or self.lookup.disabled):
                output = torch.nn.functional.silu(left).mul_(right)
            else:
                # Do not reserve a second full activation until the projection
                # has released its scratch space in the single-slice case.
                if output is None:
                    output = torch.empty_like(left, memory_format=torch.contiguous_format)
                dest = output[start:start + left.size(0)]
                if self.lookup is None or not self.lookup.run(left, right, dest, sigmoid=False):
                    _silu_into(dest, left, right)
            del left, right, pair
            start = end
        self.gate_up += 1
        return output.unsqueeze(0)
