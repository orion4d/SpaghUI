"""Load optional Krea 2 PTX kernels without caching CUDA failures."""

import errno

from studio_log import log

from .qwen_weights import torch


# torch.cuda._utils._check_cuda reports cuGetErrorString as a RuntimeError
# without the driver status code. Only known compatibility failures are safe
# to cache as unavailable. Unknown, asynchronous and allocation errors escape.
_UNSUPPORTED = {
    "the provided ptx was compiled with an unsupported toolchain",
    "no kernel image is available for execution on the device",
    "ptx jit compiler library not found",
    "ptx jit compilation was disabled",
    "cuda.bindings is not available",
}


def load_ptx(device, source, *names):
    if torch.cuda.get_device_capability(device)[0] < 8:
        return {}
    try:
        from torch.cuda._utils import _cuda_load_module

        kernels = _cuda_load_module(source, list(names))
        return {name: kernels[name] for name in names}
    except torch.cuda.OutOfMemoryError:
        raise
    except (ImportError, AttributeError, OSError, TypeError, KeyError, RuntimeError) as exc:
        if isinstance(exc, RuntimeError):
            message = str(exc).casefold().removeprefix("cuda error: ").rstrip(".")
            if message not in _UNSUPPORTED:
                raise
        if (isinstance(exc, OSError) and exc.errno not in (errno.ENOENT, errno.ENOEXEC)
                and getattr(exc, "winerror", None) not in (126, 127, 193)
                and "cannot open shared object file: No such file or directory" not in str(exc)):
            raise
        log.warning("Krea 2 · CUDA %s unavailable (%s) · using PyTorch", ", ".join(names), exc)
        return {}
