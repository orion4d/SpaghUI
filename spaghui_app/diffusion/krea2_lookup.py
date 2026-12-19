"""Use the native BF16 SiLU or sigmoid result directly in a gated product."""

from functools import lru_cache

from studio_log import log

from .krea2_cuda import load_ptx
from .qwen_weights import torch

# One thread per adjacent pair. The right operand may be a separate
# attention head or the second half of a paired feed-forward projection.
# Strides are in pairs. A head always spans 64 pairs, including for the
# virtual heads of a flat feed-forward tensor.
_PTX = r"""
.version 7.0
.target sm_80
.address_size 64

.visible .entry krea_lookup(
    .param .u64 Left, .param .u64 Right, .param .u64 Table, .param .u64 Out,
    .param .u32 LeftStride, .param .u32 RightStride, .param .u32 HeadStride
)
.reqntid 256, 1, 1
{
    .reg .b64 left, right, table, dst, offL, offR, offD, addrA, addrB;
    .reg .b32 lane, group, seq, groups, channel, head, dim, ls, rs, hs, i, j, k;
    .reg .b32 indices, values, idxA, idxB, u, v, lo, hi, bits;
    .reg .b16 a16, b16;
    .reg .f32 a, b, x, y;

    ld.param.u64 left, [Left];
    ld.param.u64 right, [Right];
    ld.param.u64 table, [Table];
    ld.param.u64 dst, [Out];
    ld.param.u32 ls, [LeftStride];
    ld.param.u32 rs, [RightStride];
    ld.param.u32 hs, [HeadStride];
    mov.u32 lane, %tid.x;
    mov.u32 group, %ctaid.x;
    mov.u32 seq, %ctaid.y;
    mov.u32 groups, %nctaid.x;
    mad.lo.u32 channel, group, 256, lane;
    shr.u32 head, channel, 6;
    and.b32 dim, channel, 63;
    mad.lo.u32 i, seq, ls, channel;
    mad.lo.u32 j, seq, rs, dim;
    mad.lo.u32 j, head, hs, j;
    mad.lo.u32 k, seq, groups, group;
    mad.lo.u32 k, k, 256, lane;
    mul.wide.u32 offL, i, 4;
    mul.wide.u32 offR, j, 4;
    mul.wide.u32 offD, k, 4;
    add.u64 left, left, offL;
    add.u64 right, right, offR;
    add.u64 dst, dst, offD;
    ld.global.b32 indices, [left];
    ld.global.b32 values, [right];
    and.b32 idxA, indices, 0xffff;
    shr.u32 idxB, indices, 16;
    mul.wide.u32 addrA, idxA, 2;
    mul.wide.u32 addrB, idxB, 2;
    add.u64 addrA, table, addrA;
    add.u64 addrB, table, addrB;
    ld.global.u16 u, [addrA];
    ld.global.u16 v, [addrB];
    shl.b32 lo, values, 16;
    and.b32 hi, values, 0xffff0000;
    mov.b32 x, lo;
    mov.b32 y, hi;
    shl.b32 u, u, 16;
    shl.b32 v, v, 16;
    mov.b32 a, u;
    mov.b32 b, v;
    mul.rn.f32 a, a, x;
    mul.rn.f32 b, b, y;
    cvt.rn.bf16.f32 a16, a;
    cvt.rn.bf16.f32 b16, b;
    mov.b32 bits, {a16, b16};
    st.global.b32 [dst], bits;
    ret;
}
"""


@lru_cache(maxsize=None)
def _load(device):
    return load_ptx(device, _PTX, "krea_lookup").get("krea_lookup")


def _strides(left, right, out, sigmoid):
    if (left.ndim != 2 or not 0 < left.size(0) <= 65535 or not 0 < left.size(1) <= 65536
            or left.size(1) % 512 or out.shape != left.shape or not out.is_contiguous()):
        return None
    for t in (left, right, out):
        if (t.device != left.device or t.layout != torch.strided or t.dtype != torch.bfloat16
                or t.is_neg() or t.stride(-1) != 1 or t.data_ptr() % 4):
            return None
    rows, width = left.shape
    if sigmoid:
        if right.shape != (1, width // 128, rows, 128):
            return None
        row_stride, head_stride = right.stride(2), right.stride(1)
    else:
        if right.shape != left.shape:
            return None
        row_stride, head_stride = right.stride(0), 128
    strides = left.stride(0), row_stride, head_stride
    if any(n <= 0 or n % 2 or n >= 2**32 for n in strides):
        return None
    ls, rs, hs = (n // 2 for n in strides)
    if ((rows - 1) * ls + width // 2 > 2**32
            or (rows - 1) * rs + (width // 128 - 1) * hs + 64 > 2**32):
        return None
    return ls, rs, hs


def _table(device, sigmoid):
    # Reinterpret the entire set of bit patterns, including negative zero.
    # Construct with the same PyTorch operations used by the fallback.
    values = torch.arange(65536, device=device, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    return values.sigmoid() if sigmoid else torch.nn.functional.silu(values)


class Lookup:
    """Two 128 KiB tables per sampling run. Never retain a model or activation."""

    def __init__(self):
        self.tables = {}
        self.checked = set()
        self.silu_calls = self.sigmoid_calls = 0
        self.disabled = self.mismatch = False

    def close(self):
        self.tables.clear()

    def run(self, left, right, out, *, sigmoid):
        if (self.disabled or not left.is_cuda or torch.is_grad_enabled()
                or torch.is_autocast_enabled()):
            return False
        strides = _strides(left, right, out, sigmoid)
        if strides is None:
            return False
        with torch.cuda.device(left.device):
            if torch.cuda.is_current_stream_capturing():
                return False
            kernel = _load(left.device)
            if kernel is None:
                self.disabled = True
                return False
            key = (left.device, sigmoid)
            table = self.tables.get(key)
            if table is None:
                table = _table(*key)
                self.tables[key] = table
            kernel(grid=(left.size(1) // 512, left.size(0), 1), block=(256, 1, 1),
                   args=[left, right, table, out, *strides])
            shape = (key, left.shape, strides)
            if shape not in self.checked:
                # Match all bits of the first real result for each layout,
                # including the final, potentially shorter, SwiGLU slice.
                for i in range(0, left.size(0), 512):
                    rows = slice(i, i + 512)
                    if sigmoid:
                        ref = left[rows].sigmoid()
                        ref.unflatten(-1, (-1, 128)).mul_(right[0, :, rows].transpose(0, 1))
                    else:
                        ref = torch.nn.functional.silu(left[rows]).mul_(right[rows])
                    if not torch.equal(ref.view(torch.int16), out[rows].view(torch.int16)):
                        self.disabled = self.mismatch = True
                        log.warning("Krea 2 · BF16 activation mismatch · using PyTorch")
                        return False
                    del ref
                self.checked.add(shape)
            if sigmoid:
                self.sigmoid_calls += 1
            else:
                self.silu_calls += 1
            return True
