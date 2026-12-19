"""Krea 2 image block arithmetic with explicit BF16 rounding at each stage."""

from functools import lru_cache

from studio_log import log

from . import krea2_int8 as convrot
from .krea2_cuda import load_ptx
from .qwen_weights import torch


def _unpack(bits, a, b):
    # BF16 stores the upper half of the IEEE float. Preserve signed zero.
    return f"""
    shl.b32 lo, {bits}, 16;
    and.b32 hi, {bits}, 0xffff0000;
    mov.b32 {a}, lo;
    mov.b32 {b}, hi;
"""


def _round(a, b):
    return f"""
    cvt.rn.bf16.f32 a16, {a};
    cvt.rn.bf16.f32 b16, {b};
    mov.b32 bits, {{a16, b16}};
"""


def _entry(residual):
    # Both variants broadcast the factor across tokens. The modulation
    # consumes native FP32 RMS output and broadcasts the shift as well.
    name = "krea_res" if residual else "krea_mod"
    shift = "offset" if residual else "channelOffset"
    read = """
    add.u64 x, x, offset;
    ld.global.b32 bits, [x];
""" if residual else """
    mul.wide.u32 wide, pair, 8;
    add.u64 x, x, wide;
    ld.global.v2.f32 {a, b}, [x];
""" + _round("a", "b")
    return f"""
.visible .entry {name}(
    .param .u64 X, .param .u64 Factor, .param .u64 Addend, .param .u64 Out
)
.reqntid 256, 1, 1
{{
    .reg .b64 x, factor, addend, dst, offset, channelOffset, wide;
    .reg .b32 lane, group, seq, groups, pair, channel, bits, scale, bias, lo, hi;
    .reg .b16 a16, b16;
    .reg .f32 a, b, fa, fb, da, db;

    ld.param.u64 x, [X];
    ld.param.u64 factor, [Factor];
    ld.param.u64 addend, [Addend];
    ld.param.u64 dst, [Out];
    mov.u32 lane, %tid.x;
    mov.u32 group, %ctaid.x;
    mov.u32 seq, %ctaid.y;
    mov.u32 groups, %nctaid.x;
    mad.lo.u32 pair, seq, groups, group;
    mad.lo.u32 pair, pair, 256, lane;
    mad.lo.u32 channel, group, 256, lane;
    mul.wide.u32 offset, pair, 4;
    mul.wide.u32 channelOffset, channel, 4;
    add.u64 dst, dst, offset;
    add.u64 factor, factor, channelOffset;
    add.u64 addend, addend, {shift};
    ld.global.b32 scale, [factor];
    ld.global.b32 bias, [addend];
    {read}
    {_unpack("bits", "a", "b")}
    {_unpack("scale", "fa", "fb")}
    mul.rn.f32 a, fa, a;
    mul.rn.f32 b, fb, b;
    {_round("a", "b")}
    {_unpack("bits", "a", "b")}
    {_unpack("bias", "da", "db")}
    add.rn.f32 a, da, a;
    add.rn.f32 b, db, b;
    {_round("a", "b")}
    st.global.b32 [dst], bits;
    ret;
}}
"""


_PTX = """
.version 7.0
.target sm_80
.address_size 64
""" + _entry(False) + _entry(True)


@lru_cache(maxsize=None)
def _load(device):
    return load_ptx(device, _PTX, "krea_mod", "krea_res") or None


def _layout(x, factor, addend, residual, *, before_rms=False):
    if (x.ndim != 3 or x.size(0) != 1 or not 0 < x.size(1) <= 65535
            or not 0 < x.size(2) <= 16384 or x.size(2) % 512
            or factor.shape != (1, 1, x.size(2))
            or addend.shape != (x.shape if residual else factor.shape)
            or x.dtype != (torch.bfloat16 if residual or before_rms else torch.float32)
            or factor.dtype != torch.bfloat16 or addend.dtype != torch.bfloat16):
        return False
    return all(t.device == x.device and t.layout == torch.strided and t.is_contiguous()
               and not t.is_neg() and not t.data_ptr() % (2 * t.element_size())
               for t in (x, factor, addend))


class Pointwise:
    """One sampler invocation. Cache only shapes, never activations."""

    def __init__(self):
        self.checked = set()
        self.tiles = None
        self.modulations = self.residuals = 0
        self.disabled = self.mismatch = False

    def _run(self, x, factor, addend, *, residual):
        if self.disabled or not x.is_cuda or not _layout(x, factor, addend, residual):
            return None
        name = "krea_res" if residual else "krea_mod"
        with torch.cuda.device(x.device):
            if torch.cuda.is_current_stream_capturing():
                return None
            kernels = _load(x.device)
            if kernels is None:
                self.disabled = True
                return None
            out = torch.empty_like(x, dtype=torch.bfloat16)
            kernels[name](grid=(x.size(2) // 512, x.size(1), 1), block=(256, 1, 1),
                          args=[x, factor, addend, out])
            shape = (name, x.device, x.shape)
            if shape not in self.checked:
                # Check the whole first tensor with bounded scratch space.
                for i in range(0, x.size(1), 2048):
                    rows = slice(i, i + 2048)
                    part = x[:, rows]
                    ref = (addend[:, rows] + factor * part if residual
                           else factor * part.bfloat16() + addend)
                    if not torch.equal(ref.view(torch.int16), out[:, rows].view(torch.int16)):
                        self.disabled = self.mismatch = True
                        log.warning("Krea 2 · %s mismatch · using PyTorch", name)
                        return None
                    del ref
                self.checked.add(shape)
            if residual:
                self.residuals += 1
            else:
                self.modulations += 1
            return out

    def _modulate(self, norm, x, scale, shift):
        from diffusers.models.transformers.transformer_krea2 import Krea2RMSNorm

        factor = 1.0 + scale
        if (self.disabled or type(norm) is not Krea2RMSNorm or not convrot._plain(norm)
                or norm.weight.dtype != torch.float32 or x.dtype != torch.bfloat16):
            return factor * norm(x) + shift
        if (self.tiles is not None and x.is_cuda and not torch.is_grad_enabled()
                and not torch.is_autocast_enabled() and _layout(x, factor, shift, False, before_rms=True)):
            with torch.cuda.device(x.device):
                if not torch.cuda.is_current_stream_capturing():
                    kernels = _load(x.device)
                    if kernels is not None:
                        out = self.tiles.run(norm, x, kernels["krea_mod"], (factor, shift))
                        if out is not None:
                            self.modulations += 1
                            self.checked.add(("tiled_mod", x.device, x.shape))
                            return out
        # Krea2RMSNorm always computes in FP32, then casts to the input
        # dtype. Keep its exact reduction and defer only that final cast.
        normalized = norm(x.float())
        out = self._run(normalized, factor, shift, residual=False)
        if out is not None:
            return out
        rounded = normalized.bfloat16()
        del normalized
        return factor * rounded + shift

    def _residual(self, x, gate, branch):
        out = self._run(branch, gate, x, residual=True)
        return out if out is not None else x + gate * branch

    def block(self, layer, hidden_states, temb, image_rotary_emb, attention_mask=None):
        x = hidden_states
        if (self.disabled or attention_mask is not None or layer.training or torch.is_grad_enabled()
                or torch.is_autocast_enabled() or convrot.global_hooks()
                or not x.is_cuda or x.dtype != torch.bfloat16
                or x.ndim != 3 or x.size(0) != 1 or x.size(2) % 512
                or temb.shape != (1, 1, 6 * x.size(2)) or temb.dtype != torch.bfloat16
                or layer.scale_shift_table.dtype != torch.bfloat16):
            return type(layer).forward(layer, x, temb, image_rotary_emb, attention_mask)
        values = temb.unflatten(-1, (6, -1)) + layer.scale_shift_table
        s1, b1, g1, s2, b2, g2 = values.unbind(-2)
        branch = layer.attn(self._modulate(layer.norm1, x, s1, b1),
                            attention_mask=attention_mask, image_rotary_emb=image_rotary_emb)
        x = self._residual(x, g1, branch)
        del branch
        return self._residual(x, g2, layer.ff(self._modulate(layer.norm2, x, s2, b2)))
