"""Limit the lifetime of Krea 2 FP32 RMS temporaries to a strip of tokens."""

import ctypes
from functools import lru_cache

from studio_log import log

from .qwen_weights import torch


@lru_cache(maxsize=1)
def _driver():
    # PyTorch's optional PTX wrapper can look up the driver library and
    # marshal a fresh parameter list on every launch. Bind it once if the
    # wrapper exposes the expected CUDA driver interface. Never patch torch.
    try:
        from torch.cuda._utils import _CudaKernel, _check_cuda, _get_gpu_runtime_library
        return _CudaKernel, _get_gpu_runtime_library().cuLaunchKernel, _check_cuda
    except (ImportError, OSError, AttributeError):
        return None


def _launcher(kernel, device, groups):
    driver = _driver() if device.type == "cuda" else None
    ptr = ctypes.c_void_p
    if (driver is None or type(kernel) is not driver[0]
            or not isinstance(getattr(kernel, "func", None), ptr) or not kernel.func.value):
        def regular(y, a, b, dst):
            kernel(grid=(groups, dst.size(1), 1), block=(256, 1, 1), args=[y, a, b, dst])
        return regular

    _, launch, check = driver
    stream = ptr(torch.cuda.current_stream(device).cuda_stream)
    # Both existing kernels take four pointers. The CUDA parameter array
    # points to the host slots holding those pointers. Keep both arrays
    # local to the current call and stream, even on multi-GPU systems.
    slots = (ptr * 4)()
    args = (ptr * 4)(*(ctypes.addressof(slots) + i * ctypes.sizeof(ptr) for i in range(4)))

    def submit(y, a, b, dst):
        slots[:] = y.data_ptr(), a.data_ptr(), b.data_ptr(), dst.data_ptr()
        check(launch(kernel.func, groups, dst.size(1), 1, 256, 1, 1, 0, stream, args, None))
    return submit


class RMSTiles:
    """One sampler run. Only shape metadata survives a call."""

    def __init__(self, l2_bytes):
        self.l2_bytes = l2_bytes
        self.checked = set()
        self.rotations = self.modulations = self.strips = 0
        self.mismatch = False

    def run(self, norm, x, kernel, params, *, rotate=None):
        # The callers validate the native, hook-free norm, CUDA context,
        # kernel and its broadcast operands. Never cut a reduction dimension.
        if (self.mismatch or self.l2_bytes < 16 << 20 or x.size(-1) != norm.dim
                or norm.weight.shape != (norm.dim,) or norm.weight.device != x.device
                or x.is_neg() or x.stride(-1) != 1):
            return None
        width = x.numel() // x.size(1)
        # Allow a quarter of L2 per FP32 buffer. Leave space for BF16
        # input/output, angles, parameters and unrelated traffic.
        rows = (self.l2_bytes // (16 * width)) // 32 * 32
        if not rows or x.size(1) <= rows:
            return None

        rope = rotate is not None
        key = (rope, x.device, x.shape, x.stride(), norm.eps)
        # Check the whole first result against the unsliced, native BF16
        # path. Compute this before allocating the final destination.
        reference = norm(x) if key not in self.checked else None
        out = torch.empty_like(x, memory_format=torch.contiguous_format)
        # Same zero-centred FP32 scale and native reduction as Krea2RMSNorm.
        # Only the last BF16 conversion stays in the existing CUDA kernel.
        weight = norm.weight + 1.0
        dims = (norm.dim,)
        eps = norm.eps
        submit = _launcher(kernel, x.device, width // 512)
        for start in range(0, x.size(1), rows):
            part = slice(start, start + rows)
            a, b = params
            if rope:
                a, b = a[part], b[part]
            dst = out[:, part]
            y = torch.nn.functional.rms_norm(x[:, part].float(), dims, weight, eps)
            if (not y.is_contiguous() or y.dtype != torch.float32 or y.is_neg()
                    or y.data_ptr() % 8 or y.shape != dst.shape or y.device != dst.device):
                return None
            submit(y, a, b, dst)
            del y
        if reference is not None:
            # Fewer host synchronizations than checking inside the strip loop.
            for start in range(0, x.size(1), 2048):
                part = slice(start, start + 2048)
                a, b = params
                if rope:
                    a, b = a[part], b[part]
                dst = out[:, part]
                ref = (rotate(reference[:, part], (a, b), sequence_dim=1) if rope
                       else a * reference[:, part] + b)
                if not torch.equal(ref.view(torch.int16), dst.view(torch.int16)):
                    self.mismatch = True
                    log.warning("Krea 2 · Tiled RMS mismatch · using full tensors")
                    return None
                del ref
        self.checked.add(key)
        self.strips += (x.size(1) + rows - 1) // rows
        self.rotations += int(rope)
        self.modulations += int(not rope)
        return out
