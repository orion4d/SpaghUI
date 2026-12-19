"""One-pass Krea 2 rotation for the standard contiguous CUDA layout."""

from functools import lru_cache

from studio_log import log

from .krea2_cuda import load_ptx
from .qwen_weights import torch

# One thread per adjacent pair, four 128-channel heads per CTA. The driver
# assembles this once. No CUDA toolkit, C++ build or third-party JIT needed.
# Keep both angle lanes and round both products before the FP32 addition.
# In particular, do NOT contract the multiply and add into an FMA.
_HEADER = r"""
.version 7.0
.target sm_80
.address_size 64

.visible .entry krea_rotate(
    .param .u64 X, .param .u64 Cos, .param .u64 Sin, .param .u64 Out
)
.reqntid 256, 1, 1
{
    .reg .b64 x, c, s, dst, pairOffset, angleOffset;
    .reg .b32 lane, group, seq, groups, pair, angle, bits, lo, hi;
    .reg .b16 a16, b16;
    .reg .f32 a, b, ca, cb, sa, sb, ac, bc, bs, asine;

    ld.param.u64 x, [X];
    ld.param.u64 c, [Cos];
    ld.param.u64 s, [Sin];
    ld.param.u64 dst, [Out];
    mov.u32 lane, %tid.x;
    mov.u32 group, %ctaid.x;
    mov.u32 seq, %ctaid.y;
    mov.u32 groups, %nctaid.x;
    mad.lo.u32 pair, seq, groups, group;
    mad.lo.u32 pair, pair, 256, lane;
    and.b32 angle, lane, 63;
    mad.lo.u32 angle, seq, 64, angle;
    mul.wide.u32 pairOffset, pair, 4;
    mul.wide.u32 angleOffset, angle, 8;
    add.u64 x, x, pairOffset;
    add.u64 dst, dst, pairOffset;
    add.u64 c, c, angleOffset;
    add.u64 s, s, angleOffset;

"""
_ROTATE = r"""
    ld.global.v2.f32 {ca, cb}, [c];
    ld.global.v2.f32 {sa, sb}, [s];
    shl.b32 lo, bits, 16;
    and.b32 hi, bits, 0xffff0000;
    mov.b32 a, lo;
    mov.b32 b, hi;
    mul.rn.f32 ac, a, ca;
    mul.rn.f32 bc, b, cb;
    neg.f32 b, b;
    mul.rn.f32 bs, b, sa;
    mul.rn.f32 asine, a, sb;
    add.rn.f32 ac, ac, bs;
    add.rn.f32 bc, bc, asine;
    cvt.rn.bf16.f32 a16, ac;
    cvt.rn.bf16.f32 b16, bc;
    mov.b32 bits, {a16, b16};
    st.global.b32 [dst], bits;
    ret;
}
"""


_PTX = _HEADER + "    ld.global.b32 bits, [x];" + _ROTATE

# The FP32 input occupies twice as many bytes as the BF16 output. Apply
# the second half of its byte offset and explicitly reproduce the cast
# normally performed by Krea2RMSNorm before rotating either lane.
_DIRECT_PTX = _HEADER + r"""    add.u64 x, x, pairOffset;
    ld.global.v2.f32 {a, b}, [x];
    cvt.rn.bf16.f32 a16, a;
    cvt.rn.bf16.f32 b16, b;
    mov.b32 bits, {a16, b16};""" + _ROTATE


@lru_cache(maxsize=None)
def _load(device):
    return load_ptx(device, _PTX, "krea_rotate").get("krea_rotate")


@lru_cache(maxsize=None)
def _load_direct(device):
    return load_ptx(device, _DIRECT_PTX, "krea_rotate").get("krea_rotate")


def _supported(x, angles):
    if (x.ndim != 4 or x.shape[0] != 1 or x.shape[2] not in (12, 48) or x.shape[3] != 128
            or not 0 < x.shape[1] <= 65535 or not isinstance(angles, (tuple, list))):
        return False
    return len(angles) == 2 and all(
        t.shape == (x.shape[1], 128) and t.dtype == torch.float32 and t.device == x.device
        and t.layout == torch.strided and t.is_contiguous() and not t.is_neg()
        and not t.data_ptr() % 8 for t in angles)


def _layout(x, angles, *, direct=False):
    return (x.dtype == (torch.float32 if direct else torch.bfloat16)
            and x.layout == torch.strided and x.is_contiguous() and not x.is_neg()
            and not x.data_ptr() % (8 if direct else 4) and _supported(x, angles))


class Rotation:
    """One sampler invocation. Never retain any GPU tensors."""

    def __init__(self):
        self.checked = set()
        self.tiles = None
        self.calls = 0
        self.direct_calls = 0
        self.disabled = False
        self.mismatch = False

    def run(self, x, angles, native):
        if self.mismatch:
            return native(x, angles, sequence_dim=1)
        if self.disabled or not x.is_cuda or not _layout(x, angles):
            return None
        with torch.cuda.device(x.device):
            if torch.cuda.is_current_stream_capturing():
                return None
            kernel = _load(x.device)
            if kernel is None:
                self.disabled = True
                return None
            out = self._rotate(kernel, x, angles, native)
            return out if out is not None else native(x, angles, sequence_dim=1)

    def norm_rotate(self, norm, x, angles, native):
        from diffusers.models.transformers.transformer_krea2 import Krea2RMSNorm
        from .krea2_int8 import _plain

        # A QKV split may be strided. Only the normalized result goes to
        # the kernel, so check that tensor's contiguous layout after RMS.
        if torch.is_grad_enabled() or torch.is_autocast_enabled():
            return native(norm(x), angles, sequence_dim=1)
        if (self.disabled or self.mismatch or not x.is_cuda
                or type(norm) is not Krea2RMSNorm or not _plain(norm)
                or norm.weight.dtype != torch.float32 or norm.weight.device != x.device
                or x.dtype != torch.bfloat16 or x.layout != torch.strided or not _supported(x, angles)):
            return self._fallback(norm(x), angles, native)
        with torch.cuda.device(x.device):
            if torch.cuda.is_current_stream_capturing():
                return native(norm(x), angles, sequence_dim=1)
            kernel = _load_direct(x.device)
            if kernel is None:
                return self._fallback(norm(x), angles, native)
            if self.tiles is not None:
                out = self.tiles.run(norm, x, kernel, angles, rotate=native)
                if out is not None:
                    self.direct_calls += 1
                    self.calls += 1
                    self.checked.add((x.device, x.shape, "tiled"))
                    return out
            # The module always normalizes in float32; its input dtype
            # determines the return cast only. Never invoke a norm twice.
            normalized = norm(x.float())
            if _layout(normalized, angles, direct=True):
                out = self._rotate(kernel, normalized, angles, native)
                if out is not None:
                    self.direct_calls += 1
                    return out
            rounded = normalized.bfloat16()
            del normalized
            return self._fallback(rounded, angles, native)

    def _fallback(self, rounded, angles, native):
        out = self.run(rounded, angles, native)
        return out if out is not None else native(rounded, angles, sequence_dim=1)

    def _rotate(self, kernel, x, angles, native):
        out = torch.empty_like(x, dtype=torch.bfloat16)
        kernel(grid=(x.size(2) // 4, x.size(1), 1), block=(256, 1, 1), args=[x, *angles, out])
        shape = (x.device, x.shape, x.dtype)
        if shape not in self.checked:
            # Check every output bit for each input dtype and CFG shape.
            # Bound temporary storage even for large portraits.
            for i in range(0, x.size(1), 2048):
                rows = slice(i, i + 2048)
                ref = native(x[:, rows].bfloat16(), tuple(t[rows] for t in angles), sequence_dim=1)
                if not torch.equal(ref.view(torch.int16), out[:, rows].view(torch.int16)):
                    self.mismatch = True
                    log.warning("Krea 2 · CUDA RoPE mismatch · using native rotation")
                    return None
                del ref
            self.checked.add(shape)
        self.calls += 1
        return out
