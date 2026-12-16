"""H3-only read-ahead and one-block lookahead for SpaghUI DynamicVRAM."""
from contextlib import contextmanager, ExitStack
from time import perf_counter
import os
import threading

import torch

MIB = 2 ** 20


def _warm_pages(units, budget, stop, progress):
    """Read one byte per page ahead of pageable CUDA copies, without cloning weights."""
    import mmap
    import numpy as np
    with torch.inference_mode():
        for unit in units:
            if unit.loaded:
                continue
            if unit.size > budget or stop.is_set():
                break
            budget -= unit.size
            for slot in unit.slots:
                x = slot.cpu
                if stop.is_set():
                    return
                if (x.nbytes < MIB or not x.is_contiguous() or x.device.type != 'cpu'
                        or x.layout != torch.strided):
                    continue
                try:
                    data = x.detach().reshape(-1).view(torch.uint8).numpy()
                except (TypeError, RuntimeError):
                    continue
                # Keep cancellation responsive even for multi-GiB embeddings.
                for start in range(0, len(data), 16 * MIB):
                    if stop.is_set():
                        return
                    np.add.reduce(data[start:start+16*MIB:mmap.PAGESIZE], dtype=np.uint64)
                    progress[0] += min(len(data) - start, 16 * MIB)


@contextmanager
def _read_ahead(units, budget, component, progress):
    import psutil
    budget = min(budget, psutil.virtual_memory().available // 2)
    limit = getattr(component, 'ram_gib', 0)
    if limit:
        budget = min(budget, limit * 2**30 - psutil.Process().memory_info().rss - 512 * MIB)
    if budget < MIB:
        yield
        return
    stop = threading.Event()
    worker = threading.Thread(target=_warm_pages, args=(units, budget, stop, progress),
                              name='H3 weight read-ahead', daemon=True)
    try:
        worker.start()
    except RuntimeError:
        yield
        return
    try:
        yield
    finally:
        stop.set()
        worker.join()


def _headroom(free, raw_free, total, base_size, largest):
    # DynamicVRAM counts unused allocator cache as available. That cache can
    # belong to a different stream. Take only the missing part of the guard,
    # so a lower user budget already providing the margin is left alone.
    target = min(total // 8, 3 * 2**30)
    extra = max(0, free + target - raw_free)
    # Leave room for the original activation policy on small cards.
    return min(extra, max(0, free - base_size - 3 * largest)), target // 2


def _layout(unit):
    """256-byte aligned offsets. A tied tensor uses one slice of the slot."""
    offsets = {}
    size = 0
    for slot in unit.slots:
        x = slot.cpu
        if id(x) in offsets:
            continue
        if (x.layout != torch.strided or not x.is_contiguous() or x.is_quantized
                or x.is_conj() or x.is_neg() or x.nbytes == 0):
            return None
        offsets[id(x)] = size
        size += (x.nbytes + 255) & ~255
    return size, offsets


class _Lookahead:
    """Two private CUDA buffers shared by successive nonresident H3 blocks."""
    def __init__(self, memory, stream, guard=0, floor=0):
        self.memory = memory
        self.stream = stream
        self.count = self.nbytes = 0
        self.guard, self.floor = guard, floor
        self.min_free = None
        self.raw_skips = self.budget_skips = self.other_skips = 0
        self.reused = self.allocations = 0
        self.idle = []
        self.busy = {}
        self.layouts = {}
        self.capacity = 0

    def plan(self, trunk):
        self.layouts = {u: _layout(u) for u in trunk if not u.loaded}
        self.capacity = max((p[0] for p in self.layouts.values() if p), default=0)

    def observe(self):
        raw, _ = torch.cuda.mem_get_info(self.memory.device)
        if self.min_free is None or raw < self.min_free:
            self.min_free = raw
        return raw

    def retire(self, unit):
        if unit.active or unit in self.memory.preferred:
            return
        if unit.loaded:
            unit.offload()
            self.memory.cache.pop(unit, None)
        buf = self.busy.pop(unit, None)
        if buf is not None and self.stream is not None:
            # record_stream protects allocator lifetime. Also fence actual reuse
            # because we overwrite this storage without returning it to PyTorch.
            done = torch.cuda.current_stream(self.memory.device).record_event()
            self.idle.append((buf, done))

    def load_next(self, unit, raw):
        if self.stream is None or unit.loaded or unit.active:
            return
        if unit not in self.layouts:
            self.layouts[unit] = _layout(unit)
        plan = self.layouts[unit]
        if plan is None or len(self.busy) >= 2:
            self.other_skips += 1
            return
        size, offsets = plan
        memory = self.memory
        match = next((i for i, (buf, _) in enumerate(self.idle) if buf.numel() >= size), None)
        # Both the driver and DynamicVRAM already count an allocated buffer.
        # Charge a full block only when storage really has to grow.
        incoming = size if match is None else 0
        if raw < self.floor + incoming:
            self.raw_skips += 1
            self.idle.clear()
            return
        free = memory.available() - self.guard
        if free < incoming:
            self.budget_skips += 1
            self.idle.clear()
            return

        compute = torch.cuda.current_stream(memory.device)
        with torch.cuda.stream(self.stream):
            if match is not None:
                buf, done = self.idle.pop(match)
                self.stream.wait_event(done)
                self.reused += 1
            else:
                if len(self.idle) + len(self.busy) >= 2:
                    self.idle.pop()
                # Mixed quantization can change block sizes. Prefer a reusable
                # slot if both limits permit it, otherwise fit only this block.
                length = max(size, self.capacity)
                if length > min(raw - self.floor, free):
                    length = size
                try:
                    buf = torch.empty(length, device=memory.device, dtype=torch.uint8)
                except torch.cuda.OutOfMemoryError:
                    self.idle.clear()
                    self.stream = None
                    self.other_skips += 1
                    return
                self.allocations += 1

            copies = {}
            for slot in unit.slots:
                x = slot.cpu
                key = id(x)
                if key in copies:
                    continue
                dest = buf.narrow(0, offsets[key], x.nbytes)
                dest.copy_(x.detach().reshape(-1).view(torch.uint8), non_blocking=True)
                value = dest.view(x.dtype).view(x.shape)
                if slot.parameter:
                    value = torch.nn.Parameter(value, requires_grad=False)
                copies[key] = value

        compute.wait_stream(self.stream)
        buf.record_stream(compute)
        # Publish only a complete block. Keep native CPU slots and normal
        # eviction/cleanup semantics, including cancellation between blocks.
        self.busy[unit] = buf
        for slot in unit.slots:
            slot.assign(copies[id(slot.cpu)])
        unit.loaded = True
        memory.cache[unit] = None
        self.count += 1
        self.nbytes += unit.size


@contextmanager
def activate_h3(memory, component, name, model, workspace, check):
    """Preserve native admission, hooks, pressure handling and cancellation."""
    dit = name == 'h3_dit'
    cuda = torch.device(memory.device).type == 'cuda'
    if not dit and not (cuda and name.endswith('_text')):
        memory.activate(name, workspace, check)
        yield
        return
    from studio_log import log
    mode = os.environ.get('SPAGHUI_H3_TRANSFERS', 'auto').lower()
    start = perf_counter()
    base, groups = memory.models[name]
    units = (base, *groups)
    free = memory.available() - workspace
    largest = max((u.size for u in groups), default=0)
    blocks = getattr(getattr(model, 'stack', None), 'blocks', ())
    by_name = {u.name: u for u in groups}
    trunk = [by_name.get(f'{name}.stack.blocks.{i}') for i in range(len(blocks))]
    overlap = (cuda and dit and mode in ('auto', 'overlap') and len(trunk) > 1 and all(trunk)
               and base.size + 2 * largest <= free < sum(u.size for u in units))
    # DynamicVRAM already retains one transfer slot. Allow one more plus
    # bounded room for live rows while two adjacent blocks are in use.
    reserve = largest + min(largest, 512 * MIB, free - base.size - 2 * largest) if overlap else 0
    guard = floor = 0
    if overlap:
        raw, total = torch.cuda.mem_get_info(memory.device)
        guard, floor = _headroom(free, raw, total, base.size, largest)
        reserve += guard
    warmed = [0]
    with ExitStack() as loading:
        if cuda and mode in ('auto', 'warm'):
            loading.enter_context(_read_ahead(units, free - reserve, component, warmed))
        memory.activate(name, workspace + reserve, check)
    if not dit:
        yield
        return
    activated = perf_counter()
    look = _Lookahead(memory, None, guard, floor)
    first, passes, refiner_released = None, 0, 0

    def begin(module, args, kwargs):
        nonlocal first, passes, refiner_released
        if first is None:
            first = perf_counter()
            # The sampler has already materialized the text features. DynamicVRAM
            # keeps the temporary refiner weights until trim(), but lookahead
            # checks the remaining budget before that eviction can take place.
            if look.stream is not None and kwargs.get('refined') is True:
                for i in range(len(getattr(module, 'refiner', ()))):
                    unit = by_name.get(f'{name}.refiner.{i}')
                    if unit is not None and unit.loaded and not unit.active and unit not in memory.preferred:
                        look.retire(unit)
                        refiner_released += unit.size
        passes += 1

    with ExitStack() as hooks:
        hooks.callback(model.register_forward_pre_hook(begin, with_kwargs=True).remove)
        if overlap and any(not u.loaded for u in trunk):
            try:
                look.stream = torch.cuda.Stream(device=memory.device)
            except torch.cuda.OutOfMemoryError:
                pass  # Keep the native on-demand path.
        if look.stream is not None:
            look.plan(trunk)
            for block, unit, following in zip(blocks, trunk, trunk[1:] + [None]):
                def after(module, args, output, nxt=following):
                    raw = look.observe()
                    if nxt is not None:
                        look.load_next(nxt, raw)
                def release(module, args, output, current=unit):
                    look.retire(current)
                hooks.callback(block.register_forward_hook(after, prepend=True).remove)
                hooks.callback(block.register_forward_hook(release).remove)
        yield
        end = perf_counter()
    # H3 samplers return CPU latents. This measures all denoising passes
    # without an extra CUDA barrier or counting model activation and VAE work.
    if first is not None:
        log.info('H3 DiT · Total inference time · %.2f s', end - first)
    if not cuda:
        return
    look.observe()
    log.debug('H3 DiT · mode=%s warm=%.2fGiB activate=%.3fs passes=%d sample=%.3fs '
             'prefetch=%d (%.2f GiB) guard=%.0fMiB min_free=%.0fMiB skipped=%d '
             '(driver=%d budget=%d other=%d) buffers=%d reuse=%d refiner_offload=%.0fMiB',
             mode, warmed[0]/2**30, activated-start, passes, end-(first or end), look.count,
             look.nbytes/2**30, guard/MIB, look.min_free/MIB,
             look.raw_skips + look.budget_skips + look.other_skips,
             look.raw_skips, look.budget_skips, look.other_skips, look.allocations, look.reused,
             refiner_released/MIB)
