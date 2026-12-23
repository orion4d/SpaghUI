"""Inference-only ERNIE BF16 modulation and residual arithmetic."""
from functools import lru_cache

import torch

from studio_log import log


def _entry(name, residual):
    # One thread processes two channels. Keep the two BF16 roundings:
    # product = rn(x * factor + -0), result = rn(product * 1 + addend).
    # A single multiply-add would remove the intermediate rounding.
    offset = "index" if residual else "channel"
    return f"""
.visible .entry {name}(
    .param .u64 X, .param .u64 Factor, .param .u64 Addend, .param .u64 Out
)
.reqntid 256, 1, 1
{{
    .reg .b64 x, f, a, dst, delta;
    .reg .b32 lane, tile, row, width, index, channel, value, scale, bias, one, negzero;
    ld.param.u64 x, [X];
    ld.param.u64 f, [Factor];
    ld.param.u64 a, [Addend];
    ld.param.u64 dst, [Out];
    mov.u32 lane, %tid.x;
    mov.u32 tile, %ctaid.x;
    mov.u32 row, %ctaid.y;
    mov.u32 width, %nctaid.x;
    mad.lo.u32 channel, tile, 256, lane;
    shl.b32 width, width, 8;
    mad.lo.u32 index, row, width, channel;
    mul.wide.u32 delta, index, 4;
    add.u64 x, x, delta;
    add.u64 dst, dst, delta;
    mul.wide.u32 delta, channel, 4;
    add.u64 f, f, delta;
    mul.wide.u32 delta, {offset}, 4;
    add.u64 a, a, delta;
    ld.global.b32 value, [x];
    ld.global.b32 scale, [f];
    ld.global.b32 bias, [a];
    mov.b32 negzero, 0x80008000;
    mov.b32 one, 0x3f803f80;
    fma.rn.bf16x2 value, value, scale, negzero;
    fma.rn.bf16x2 value, value, one, bias;
    st.global.b32 [dst], value;
    ret;
}}
"""


_PTX = """.version 7.0
.target sm_80
.address_size 64
""" + _entry("ernie_mod", False) + _entry("ernie_res", True)


@lru_cache(maxsize=4)
def _load(device):
    if torch.version.hip or torch.cuda.get_device_capability(device)[0] < 8:
        return None
    try:
        from torch.cuda._utils import _cuda_load_module
        return _cuda_load_module(_PTX, ["ernie_mod", "ernie_res"])
    except torch.cuda.OutOfMemoryError:
        raise
    except (ImportError, OSError, AttributeError, RuntimeError, TypeError) as exc:
        # Only the optional module load can fall back. Never retry a failed launch.
        if isinstance(exc, RuntimeError) and not any(word in str(exc).lower() for word in
                ("ptx", "cuda.bindings", "no kernel image", "unsupported toolchain")):
            raise
        log.warning("ERNIE · BF16 fusion unavailable (%s) · using PyTorch", type(exc).__name__)
        return None


class BF16Fusion:
    def __init__(self):
        self.verified = set()
        self.disabled = False
        self.calls = 0

    def _verify(self, key, result, reference):
        if not all(torch.equal(a.view(torch.int16), b.view(torch.int16))
                   for a, b in zip(result, reference, strict=True)):
            self.disabled = True
            log.warning("ERNIE · %s mismatch · reverting to DEV6 operations", key[0])
            return False
        self.verified.add(key)
        return True

    def rope(self, ck, q, k, rotation, q_scale, k_scale, eps):
        inplace = getattr(ck, "rms_rope_split_half_", None)
        args = (q, k, rotation, q_scale, k_scale, eps)
        if (self.disabled or not callable(inplace) or torch.is_grad_enabled()
                or q.dtype != torch.bfloat16 or k.dtype != q.dtype
                or any(t.requires_grad for t in args[:-1])):
            return ck.rms_rope_split_half(*args)
        key = ("RoPE", q.device, q.shape)
        if key in self.verified:
            return inplace(*args)
        ref = ck.rms_rope_split_half(*args)
        result = inplace(*args)
        return result if self._verify(key, result, ref) else ref

    def gelu(self, gate):
        if self.disabled or torch.is_grad_enabled() or gate.dtype != torch.bfloat16:
            return torch.nn.functional.gelu(gate)
        key = ("GELU", gate.device, gate.shape)
        if key in self.verified:
            return torch.ops.aten.gelu_(gate, approximate="none")
        ref = torch.nn.functional.gelu(gate)
        result = torch.ops.aten.gelu_(gate, approximate="none")
        return result if self._verify(key, (result,), (ref,)) else ref

    def apply(self, x, factor, addend, *, residual):
        # x is a private projection or RMSNorm result in both cases.
        if (self.disabled or not x.is_cuda or torch.is_grad_enabled()
                or x.ndim != 3 or x.size(0) != 1 or not 0 < x.size(1) <= 65535
                or not 0 < x.size(2) <= 16384 or x.size(2) % 512
                or factor.shape != (1, 1, x.size(2))
                or addend.shape != (x.shape if residual else factor.shape)
                or any(t.dtype != torch.bfloat16 or t.device != x.device
                       or not t.is_contiguous() or t.is_neg() or t.data_ptr() % 4
                       for t in (x, factor, addend))):
            return x.mul_(factor).add_(addend)
        with torch.cuda.device(x.device):
            if torch.cuda.is_current_stream_capturing():
                return x.mul_(factor).add_(addend)
            kernels = _load(x.device)
            if not kernels:
                self.disabled = True
                return x.mul_(factor).add_(addend)
            name = "ernie_res" if residual else "ernie_mod"
            key = (name, x.device, x.shape)
            # Verify each layout once. Later calls reuse the private input.
            out = x if key in self.verified else torch.empty_like(x)
            kernels[name](grid=(x.size(2)//512, x.size(1), 1), block=(256, 1, 1),
                          args=[x, factor, addend, out])
            if out is not x:
                ref = x.mul_(factor).add_(addend)
                if not self._verify(key, (out,), (ref,)):
                    return ref
            self.calls += 1
            return out
