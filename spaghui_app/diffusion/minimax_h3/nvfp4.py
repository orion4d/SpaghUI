"""Native H3 NVFP4 projection adapter for the Comfy Kitchen public API.

Checkpoint contract: Comfy-Org/comfy-quants docs/formats/nvfp4.md.
No external model implementation; packed weights remain ordinary buffers so
SpaghUI DynamicVRAM can move them without tensor-subclass handling.
"""
import torch
from torch import nn
from torch.nn import functional as F


class H3NVFP4Linear(nn.Module):
    def __init__(self, weight, block_scale, scale, bias=None, input_scale=None):
        super().__init__()
        if weight.dtype != torch.uint8 or weight.ndim != 2 or not weight.numel():
            raise ValueError('Expected packed uint8 NVFP4 matrix.')
        self.out_features, packed = weight.shape
        self.in_features = packed * 2
        if self.in_features % 16:
            raise ValueError('NVFP4 input width must be divisible by 16.')
        rows = (self.out_features + 127) // 128 * 128
        cols = (self.in_features // 16 + 3) // 4 * 4
        if block_scale.dtype not in (torch.float8_e4m3fn, torch.uint8) or block_scale.numel() != rows * cols:
            raise ValueError('Invalid NVFP4 swizzled block scales.')
        if tuple(block_scale.shape) not in ((rows, cols), (rows * cols,)):
            raise ValueError('Unsupported NVFP4 block scale storage.')
        if scale.dtype != torch.float32 or scale.numel() != 1 or not bool(torch.isfinite(scale).all()) or float(scale) <= 0:
            raise ValueError('Invalid NVFP4 global scale.')
        if input_scale is not None and (input_scale.numel() != 1 or input_scale.dtype != torch.float32 or not bool(torch.isfinite(input_scale).all()) or float(input_scale) <= 0):
            raise ValueError('Invalid NVFP4 input scale.')
        if bias is not None and (bias.shape != (self.out_features,) or not bias.is_floating_point()):
            raise ValueError('Invalid NVFP4 bias.')
        self.register_buffer('weight', weight.contiguous())
        self.register_buffer('block_scale', block_scale.contiguous().view(torch.float8_e4m3fn).reshape(rows, cols))
        self.register_buffer('scale', scale.reshape(()))
        self.register_buffer('bias', bias)
        self.register_buffer('input_scale', None if input_scale is None else input_scale.reshape(()))

    @classmethod
    def from_checkpoint(cls, checkpoint, name):
        keys = set(checkpoint.keys())
        def optional(suffix):
            key = name + suffix
            return checkpoint.get_tensor(key) if key in keys else None
        return cls(checkpoint.get_tensor(name + '.weight'), checkpoint.get_tensor(name + '.weight_scale'),
                   checkpoint.get_tensor(name + '.weight_scale_2'), optional('.bias'), optional('.input_scale'))

    def forward(self, x):
        import comfy_kitchen as ck
        if x.shape[-1] != self.in_features:
            raise ValueError('NVFP4 activation width mismatch.')
        bias = None if self.bias is None else self.bias.to(x.dtype)
        if (x.device.type == 'cuda' and torch.cuda.get_device_capability(x.device)[0] >= 10
                and x.dtype in (torch.bfloat16, torch.float16) and self.out_features % 16 == 0):
            # Pad only activation rows for the tensor-core GEMM; never repack W.
            flat = x.reshape(-1, self.in_features).contiguous()
            n = flat.shape[0]
            padded = F.pad(flat, (0, 0, 0, (-n) % 16))
            scale = self.input_scale
            if scale is None:
                scale = (flat.float().abs().amax() / (448.0 * 6.0)).clamp_min(1e-12)
            try:
                q, s = ck.quantize_nvfp4(padded, scale)
                y = ck.scaled_mm_nvfp4(q, self.weight, scale, self.scale, s, self.block_scale,
                                        bias, out_dtype=x.dtype)
                return y[:n].reshape(*x.shape[:-1], self.out_features)
            except (ck.NoCapableBackendError, ck.BackendNotImplementedError, NotImplementedError):
                pass  # Only unsupported kernel errors, not CUDA faults/OOM.
        dense = ck.dequantize_nvfp4(self.weight, self.scale, self.block_scale, x.dtype)
        return F.linear(x, dense[:self.out_features, :self.in_features], bias)
