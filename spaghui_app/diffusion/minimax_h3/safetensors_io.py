"""Read-only H3 checkpoint access, with a narrowly scoped trailing-byte fallback.

The standard safetensors reader is always preferred. The alternate reader only
accepts files with a complete, contiguous, size-checked tensor payload followed
by unused bytes. No file is rewritten, and no tensor aliases the read-only mmap.
"""
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
import json
import math
import mmap
import os
import struct
import sys


# Byte-aligned safetensors types used by H3. Unsupported encodings fail closed.
_TYPES = {
    'BOOL': ('bool', 1), 'U8': ('uint8', 1), 'I8': ('int8', 1),
    'U16': ('uint16', 2), 'I16': ('int16', 2),
    'U32': ('uint32', 4), 'I32': ('int32', 4),
    'U64': ('uint64', 8), 'I64': ('int64', 8),
    'F16': ('float16', 2), 'BF16': ('bfloat16', 2),
    'F32': ('float32', 4), 'F64': ('float64', 8),
    'F8_E4M3': ('float8_e4m3fn', 1), 'F8_E5M2': ('float8_e5m2', 1),
}
_MAX_HEADER = 100_000_000


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Duplicate safetensors header key: {key}')
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f'Invalid JSON constant: {value}')


@dataclass(frozen=True)
class _TensorInfo:
    shape: tuple
    dtype: str
    begin: int
    end: int

    def get_shape(self):
        return list(self.shape)

    def get_dtype(self):
        return self.dtype


def _validated_header(file, *, require_trailing=True):
    size = os.fstat(file.fileno()).st_size
    file.seek(0)
    raw = file.read(8)
    if len(raw) != 8:
        raise ValueError('Truncated safetensors header length.')
    length, = struct.unpack('<Q', raw)
    if not 2 <= length <= _MAX_HEADER or length > size - 8:
        raise ValueError('Invalid or truncated safetensors header length.')
    raw = file.read(length)
    if len(raw) != length or not raw.startswith(b'{'):
        raise ValueError('Invalid safetensors JSON header.')
    header = json.loads(raw.decode('utf-8'), object_pairs_hook=_unique_object,
                        parse_constant=_invalid_constant)
    if not isinstance(header, dict):
        raise ValueError('Expected safetensors header object.')
    has_metadata = '__metadata__' in header
    metadata = header.pop('__metadata__', None)
    if has_metadata and (not isinstance(metadata, dict) or
                         any(not isinstance(v, str) for v in metadata.values())):
        raise ValueError('Invalid safetensors metadata.')
    start = 8 + length
    available = size - start
    entries = {}
    for name, info in header.items():
        if not isinstance(info, dict) or set(info) != {'dtype', 'shape', 'data_offsets'}:
            raise ValueError(f'Invalid tensor descriptor: {name}')
        dtype, shape, offsets = info['dtype'], info['shape'], info['data_offsets']
        if not isinstance(dtype, str) or dtype not in _TYPES:
            raise ValueError(f'Unsupported tensor dtype: {name}')
        if not isinstance(shape, list) or len(shape) > 64 or any(
                type(d) is not int or not 0 <= d <= sys.maxsize for d in shape):
            raise ValueError(f'Invalid tensor shape: {name}')
        if not isinstance(offsets, list) or len(offsets) != 2 or any(type(x) is not int for x in offsets):
            raise ValueError(f'Invalid tensor offsets: {name}')
        begin, end = offsets
        if not 0 <= begin <= end <= available:
            raise ValueError(f'Truncated tensor or out-of-range offsets: {name}')
        if math.prod(shape) * _TYPES[dtype][1] != end - begin:
            raise ValueError(f'Tensor byte size does not match shape and dtype: {name}')
        # Also bound potential stride sizes for empty tensors.
        if math.prod(max(1, d) for d in shape) > sys.maxsize:
            raise ValueError(f'Tensor shape too large: {name}')
        entries[name] = _TensorInfo(tuple(shape), dtype, begin, end)
    cursor = 0
    for name, info in sorted(entries.items(), key=lambda item: (item[1].begin, item[1].end)):
        if info.begin != cursor:
            raise ValueError(f'Tensor payload has a gap or overlap: {name}')
        cursor = info.end
    extra = available - cursor
    if (require_trailing and extra <= 0) or not entries:
        raise ValueError('Fallback requires a complete nonempty tensor index and trailing bytes.')
    return size, start, entries, metadata, extra


class _TrailingBytesReader:
    def __init__(self, file, stack):
        if sys.byteorder != 'little':
            raise ValueError('H3 fallback requires a little-endian host.')
        size, self._start, self._entries, self._metadata, self.trailing_bytes = _validated_header(file)
        self._file = file
        self._map = stack.enter_context(mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ))
        if len(self._map) != size:
            raise ValueError('Checkpoint size changed during opening.')

    def keys(self):
        return sorted(self._entries)

    def metadata(self):
        return None if self._metadata is None else dict(self._metadata)

    def get_slice(self, name):
        # H3 loaders only need the shape and dtype of a slice, not indexing.
        return self._entries[name]

    def private_weight_reader(self):
        """Optional per-tower copy-on-write views for large, immutable weights."""
        import torch
        size = len(self._map)
        if os.fstat(self._file.fileno()).st_size != size:
            raise ValueError('Checkpoint size changed during loading.')
        try:
            # Never close this mapping in the checkpoint ExitStack. PyTorch
            # retains it until the last CPU storage is released, including
            # views kept by Dynamic VRAM after the checkpoint is closed.
            weights = mmap.mmap(self._file.fileno(), size - self.trailing_bytes,
                                access=mmap.ACCESS_COPY)
        except (OSError, MemoryError, OverflowError):
            # E.g. Windows could not reserve enough private commit space.
            return None

        def read(name):
            info = self._entries[name]
            length = info.end - info.begin
            offset = self._start + info.begin
            kind, width = _TYPES[info.dtype]
            if length < 256 * 1024 or offset % width:
                return self.get_tensor(name)
            dtype = getattr(torch, kind, None)
            if dtype is None:
                raise ValueError(f'PyTorch does not support tensor dtype {info.dtype}.')
            return torch.frombuffer(weights, dtype=dtype, count=length // width,
                                    offset=offset).reshape(info.shape)
        return read

    def get_tensor(self, name):
        import torch
        info = self._entries[name]
        dtype = getattr(torch, _TYPES[info.dtype][0], None)
        if dtype is None:
            raise ValueError(f'PyTorch does not support tensor dtype {info.dtype}.')
        if info.begin == info.end:
            return torch.empty(info.shape, dtype=dtype, device='cpu')
        # Make exactly one independent, writable CPU backing allocation. The
        # returned tensor retains its bytearray even after this mmap is closed.
        with memoryview(self._map) as view:
            with view[self._start + info.begin:self._start + info.end] as data:
                backing = bytearray(data)
        return torch.frombuffer(backing, dtype=dtype).reshape(info.shape)


@contextmanager
def open_h3_checkpoint(path):
    """Expose the CPU checkpoint interface required by the native H3 loaders."""
    from safetensors import safe_open, SafetensorError
    with ExitStack() as stack:
        try:
            reader = stack.enter_context(safe_open(os.fspath(path), framework='pt', device='cpu'))
        except SafetensorError as exc:
            message = str(exc).lower()
            if ('incomplete metadata, file not fully covered' not in message
                    and 'metadataincompletebuffer' not in message):
                raise
            file = stack.enter_context(open(path, 'rb'))
            reader = _TrailingBytesReader(file, stack)
            # Validated trailing bytes are intentionally silent during normal inference.
        # Deliberately outside the exception handler: model errors must never
        # trigger a second load or hide the actual failure.
        yield reader
