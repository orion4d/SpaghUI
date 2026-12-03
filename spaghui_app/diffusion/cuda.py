"""Locate NVIDIA runtime DLLs shipped as separate PyPI wheels on Windows."""

import os
import sys
from importlib.util import find_spec
from pathlib import Path


def configure_cuda_dlls():
    if sys.platform != "win32":
        return
    package = find_spec("torch")
    if package is None or package.origin is None:
        return
    nvidia = Path(package.origin).parent.parent / "nvidia"
    candidates = (nvidia / "cu13/bin/x86_64", nvidia / "cudnn/bin", nvidia / "cusparselt/bin")
    current = os.environ.get("PATH", "").split(os.pathsep)
    paths = [str(path) for path in candidates if path.is_dir() and str(path) not in current]
    if paths:
        os.environ["PATH"] = os.pathsep.join([*paths, *current])
