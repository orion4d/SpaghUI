"""Double-buffer the nonresident suffix of a sequential BF16 ERNIE DiT."""
from contextlib import contextmanager, ExitStack
import errno
import os

import torch

from studio_log import log

MIB = 2**20


def extra_slot(memory, tag, model, ref, workspace):
    if (ref.memory_mode != "dynamic" or torch.device(memory.device).type != "cuda"
            or torch.is_grad_enabled() or model.training
            or os.environ.get("SPAGHUI_ERNIE_PREFETCH") == "0"):
        return 0
    base, blocks = memory.models[tag]
    if len(blocks) < 4 or len(model.layers) != len(blocks):
        return 0
    size = blocks[0].size
    free = memory.available() - workspace - base.size
    # Native admission already leaves one slot. Keep two resident blocks
    # to prime the pipeline and never displace a model that fits completely.
    if not 0 < size <= 512*MIB or not 4*size <= free < len(blocks)*size:
        return 0
    for i, unit in enumerate(blocks):
        if (unit.name != f"{tag}.layers.{i}" or unit.size != size
                or sum(s.cpu.nbytes for s in unit.slots) != size
                or any(s.cpu.dtype != torch.bfloat16 or not s.cpu.is_contiguous()
                       for s in unit.slots)):
            return 0
    import psutil
    room = psutil.virtual_memory().available
    if ref.ram_gib:
        room = min(room, ref.ram_gib * 2**30 - psutil.Process().memory_info().rss)
    return size if room >= 2*size + 1024*MIB else 0


class _Buffer:
    def __init__(self, size, device, compute):
        self.host = torch.empty(size//2, device="cpu", dtype=torch.bfloat16, pin_memory=True)
        self.gpu = torch.empty(size//2, device=device, dtype=torch.bfloat16)
        self.gpu.record_stream(compute)
        self.ready = self.consumed = self.pending = None

    def stage(self, unit, stream):
        # The host can be written again only after the previous DMA read.
        if self.ready is not None:
            self.ready.synchronize()
        offset = 0
        for slot in unit.slots:
            n = slot.cpu.numel()
            self.host.narrow(0, offset, n).copy_(slot.cpu.view(-1))
            offset += n
        with torch.cuda.stream(stream):
            # The GPU slab can be overwritten only after its last kernel.
            if self.consumed is not None:
                stream.wait_event(self.consumed)
            self.gpu.copy_(self.host, non_blocking=True)
            self.ready = stream.record_event()
        self.pending = unit

    def bind(self, unit, compute):
        if self.pending is not unit:
            raise RuntimeError("Unexpected ERNIE DiT layer order.")
        compute.wait_event(self.ready)
        offset = 0
        views = []
        for slot in unit.slots:
            n = slot.cpu.numel()
            view = self.gpu.narrow(0, offset, n).view_as(slot.cpu)
            views.append(torch.nn.Parameter(view, requires_grad=False) if slot.parameter else view)
            offset += n
        for slot, view in zip(unit.slots, views):
            slot.assign(view)
        unit.loaded = True
        self.pending = None


@contextmanager
def prefetch(memory, tag, model, size, workspace, check):
    if not size:
        yield
        return
    _, units = memory.models[tag]
    first = next((i for i, unit in enumerate(units) if not unit.loaded), len(units))
    buffers = None
    if (2 <= first < len(units) and not any(u.loaded for u in units[first:])
            and memory.available() >= workspace + 2*size):
        compute = torch.cuda.current_stream(memory.device)
        try:
            stream = torch.cuda.Stream(device=memory.device)
            with torch.cuda.stream(stream):
                buffers = [_Buffer(size, memory.device, compute) for _ in range(2)]
        except (MemoryError, torch.cuda.OutOfMemoryError, OSError) as exc:
            # Only allocation failures are recoverable. Propagate CUDA execution
            # errors, cancellation and unrelated system errors unchanged.
            if (isinstance(exc, OSError) and exc.errno != errno.ENOMEM
                    and getattr(exc, "winerror", None) not in (8, 14, 1455)):
                raise
            log.warning("ERNIE · native transfers · insufficient staging memory (%s)", type(exc).__name__)
        if buffers is None:
            # Leave the exception scope before releasing a partially built pair.
            torch.cuda.empty_cache()
    if buffers is None:
        # The first activation budgeted two slots. Replan with a single slot
        # on the warm cache, before installing hooks or running any layer.
        check()
        memory.activate(tag, int(workspace), check)
        yield
        return

    def before(i):
        def bind(layer, args):
            if torch.cuda.current_stream(memory.device) != compute:
                raise RuntimeError("ERNIE DiT compute stream changed.")
            unit = units[i]
            buffers[i % 2].bind(unit, compute)
            memory.cache[unit] = None
        return bind

    def after(i):
        def advance(layer, args, output):
            buf = buffers[i % 2]
            if i >= first:
                buf.consumed = compute.record_event()
                unit = units[i]
                if unit.loaded:
                    unit.offload()
                memory.cache.pop(unit, None)
            if i + 2 < len(units):
                check()
                buf.stage(units[i+2], stream)
        return advance

    log.info("ERNIE · DiT prefetch · %d resident + %d streamed · 2 x %.0f MiB",
             first, len(units)-first, size/MIB)
    with ExitStack() as scope:
        scope.callback(stream.synchronize)
        # Bind before DynamicVRAM's enter, retire after its leave. Stage two
        # layers ahead so the other buffer can feed the next compute call.
        for i in range(first-2, len(units)):
            layer = model.layers[i]
            if i >= first:
                scope.callback(layer.register_forward_pre_hook(before(i), prepend=True).remove)
            scope.callback(layer.register_forward_hook(after(i)).remove)
        yield
