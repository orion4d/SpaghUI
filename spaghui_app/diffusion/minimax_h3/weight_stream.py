"""Optional, bounded checkpoint reads for native H3 inference.

Only original matrix storage is eligible. Keep the CPU slots authoritative
and overwrite the complete staging span from those slots on read failure.
"""

from contextlib import contextmanager
from itertools import chain
import os
from pathlib import Path
import sys
import torch

from .safetensors_io import _TYPES, _validated_header

MIB = 1 << 20


def stamp(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_mtime_ns, s.st_ctime_ns, s.st_size


def load_streamable(loader, reader, component, device, **kwargs):
    """Index the same tensors the ordinary loader receives, without keeping a file open."""
    if (
        sys.byteorder != "little"
        or torch.device(device).type != "cuda"
        or getattr(component, "memory_mode", "dynamic") != "dynamic"
        or torch.is_grad_enabled()
        or os.getenv("SPAGHUI_H3_FILE_STREAM", "1") == "0"
        or os.getenv("SPAGHUI_H3_TRANSFERS", "auto").lower() not in ("auto", "overlap")
    ):
        return loader(reader, **kwargs)
    from studio_log import log

    try:
        path = Path(component.path).resolve()
        ident = stamp(path)
        if path.suffix.lower() != ".safetensors" or getattr(component, "signature", None) != (
            ident[2],
            ident[-1],
        ):
            weights = None
        else:
            weights = FileWeights(path, ident, log)
            weights.index()
    except (OSError, ValueError, MemoryError, OverflowError) as exc:
        log.debug("H3 file index unavailable (%s)", exc)
        weights = None
    if weights is None:
        return loader(reader, **kwargs)
    model = loader(Indexed(reader, weights), **kwargs)
    weights.entries.clear()
    # Converted tensors must not keep the original checkpoint allocation alive.
    if isinstance(model, torch.nn.Module):
        live = {
            x.data_ptr()
            for x in chain(model.parameters(), model.buffers())
            if x.device.type == "cpu" and x.ndim == 2 and x.nbytes >= MIB
        }
        weights.records = {ptr: info for ptr, info in weights.records.items() if ptr in live}
    if weights.records:
        model._h3_file_weights = weights
    return model


@contextmanager
def file_stream(model):
    """Open only for activation. Never retry a failed forward or loader."""
    w = getattr(model, "_h3_file_weights", None)
    if w is None or not w.records:
        yield None
        return
    try:
        try:
            w.file = w.path.open("rb", buffering=0)
            w.check()
        except OSError as exc:
            w.disable(exc)
        yield None if w.failed else w
    finally:
        w.close()
        w.log.debug(
            "H3 file transfers · %.2f GiB · %d blocks · fallback=%s", w.sent / 2**30, w.units, w.failed
        )


class FileWeights:
    def __init__(self, path, ident, log):
        self.path, self.ident, self.log = path, ident, log
        self.file = self.slab = self.fence = None
        self.records = {}
        self.sent = self.units = 0
        self.failed = False

    def index(self):
        with self.path.open("rb") as f:
            _, self.base, self.entries, _, _ = _validated_header(f, require_trailing=False)
        if stamp(self.path) != self.ident:
            raise OSError("checkpoint changed during indexing")

    def check(self):
        st = os.fstat(self.file.fileno())
        if (st.st_size, st.st_mtime_ns) != (self.ident[-1], self.ident[2]) or stamp(
            self.path
        ) != self.ident:
            raise OSError("checkpoint changed")

    def disable(self, exc):
        if not self.failed:
            self.log.warning("H3 using native transfers (%s)", exc)
        self.failed = True

    def track(self, name, x):
        if (
            x.device.type == "cpu"
            and x.ndim == 2
            and x.nbytes >= MIB
            and x.is_contiguous()
            and name.endswith(".weight")
        ):
            item = self.entries.get(name)
            if (
                item
                and item.end - item.begin == x.nbytes
                and item.shape == tuple(x.shape)
                and getattr(torch, _TYPES[item.dtype][0], None) == x.dtype
            ):
                # nn.Parameter may be a new Python object sharing the same bytes.
                self.records[x.data_ptr()] = (
                    x.untyped_storage(),
                    x.dtype,
                    x.nbytes,
                    self.base + item.begin,
                )
        return x

    def inputs(self, unit):
        selected = {}
        for slot in unit.slots:
            x = slot.cpu
            record = self.records.get(x.data_ptr())
            if (
                record
                and record[0] is x.untyped_storage()
                and record[1] == x.dtype
                and record[2] == x.nbytes
                and x.is_contiguous()
                and not x.is_neg()
            ):
                selected[id(x)] = (x, record[3])
        return selected

    def fill(self, host, offsets, selected):
        # readinto uses a writable, non-owning byte view of the CPU slab.
        # Fail before enqueueing any copy if a span could not be read fully.
        self.check()
        view = memoryview(host.numpy()).cast("B")
        size = 0
        for key, (x, offset) in selected.items():
            pos = offsets[key]
            if not 0 <= pos <= len(view) - x.nbytes:
                raise ValueError("transfer span out of bounds")
            self.file.seek(offset)
            dest = view[pos : pos + x.nbytes]
            while dest:
                n = self.file.readinto(dest)
                if not n:
                    raise OSError("short checkpoint read")
                dest = dest[n:]
            size += x.nbytes
        self.check()
        self.sent += size
        self.units += 1

    def stage_text(self, unit, host, offsets):
        selected = self.inputs(unit)
        if selected:
            try:
                self.fill(host, offsets, selected)
            except (OSError, ValueError, MemoryError) as exc:
                self.disable(exc)
                return set()
        return set(selected)

    @contextmanager
    def stage_block(self, unit, stream, capacity):
        """One host slab shared across both GPU buffers. Fence it before reuse."""
        if self.failed:
            yield {}
            return
        capacity = min(512 * MIB, capacity) if self.slab is None else self.slab.numel()
        selected, offsets = pack_host(self.inputs(unit), capacity)
        if not selected:
            yield {}
            return
        self.drain()
        try:
            if self.slab is None:
                self.slab = torch.empty(capacity, dtype=torch.uint8, device="cpu", pin_memory=True)
            self.fill(self.slab, offsets, selected)
        except (RuntimeError, OSError, ValueError, MemoryError) as exc:
            self.disable(exc)
            yield {}
            return
        sources = {key: self.slab.narrow(0, offsets[key], x.nbytes) for key, (x, _) in selected.items()}
        try:
            yield sources
        finally:
            try:
                self.fence = stream.record_event()
            except BaseException:
                stream.synchronize()
                raise

    def drain(self):
        if self.fence is not None:
            self.fence.synchronize()
            self.fence = None

    def close(self):
        try:
            self.drain()
        finally:
            self.slab = None
            self.records.clear()
            if self.file is not None:
                self.file.close()


class Indexed:
    def __init__(self, reader, weights):
        self.original = reader
        self.weights = weights

    def __getattr__(self, key):
        return getattr(self.original, key)

    def get_tensor(self, name):
        return self.weights.track(name, self.original.get_tensor(name))

    def private_weight_reader(self):
        factory = getattr(self.original, "private_weight_reader", None)
        fn = factory() if factory else None
        if fn is not None:
            return lambda name: self.weights.track(name, fn(name))
        return None


def pack_host(selected, cap):
    # The GPU layout can be larger than the pinned CPU staging area. Give
    # large eligible matrices priority. The rest keep their native sources.
    packed, offsets, used = {}, {}, 0
    for key, pair in sorted(selected.items(), key=lambda entry: -entry[1][0].nbytes):
        n = pair[0].nbytes
        if used + n <= cap:
            packed[key] = pair
            offsets[key] = used
            used += (n + 255) & ~255
    return packed, offsets
