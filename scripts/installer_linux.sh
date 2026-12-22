#!/usr/bin/env bash
# Install SpaghUI in a project-local Python environment.
set -euo pipefail

fail() { printf 'SpaghUI: %s\n' "$*" >&2; exit 1; }
usage() {
    cat <<'HELP'
Usage: bash scripts/installer_linux.sh [--mode auto|cpu|cuda] [--python PATH] [--tensorrt]
  --mode auto     Keep the installed PyTorch backend, otherwise detect NVIDIA.
  --mode cpu      Install CPU wheels.
  --mode cuda     Install CUDA wheels and verify GPU access.
  --python PATH   Interpreter for a new .venv (Python 3.13 or 3.12, 64-bit).
  --tensorrt      Include the optional TensorRT dependencies (CUDA only).
HELP
}

mode=auto
bootstrap=
optional=()
while (( $# )); do
    case "$1" in
        --mode) mode=${2:?Missing value for --mode}; shift 2 ;;
        --python) bootstrap=${2:?Missing value for --python}; shift 2 ;;
        --tensorrt) optional=(--tensorrt); shift ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; fail "Unknown option: $1" ;;
    esac
done
case "$mode" in auto|cpu|cuda) ;; *) fail "Use --mode auto, cpu or cuda." ;; esac
if [[ $mode == cpu && ${#optional[@]} != 0 ]]; then
    fail "TensorRT requires CUDA. Use --mode cuda --tensorrt."
fi
if [[ -n $bootstrap && $bootstrap == */* && $bootstrap != /* ]]; then
    bootstrap="$PWD/$bootstrap"
fi

script=$(readlink -f -- "${BASH_SOURCE[0]}")
cd -- "$(dirname -- "$script")/.."
for file in app.py requirements.txt scripts/update_dependencies.py scripts/check_install.py; do
    [[ -f $file ]] || fail "Missing $file. Place this script in the SpaghUI scripts directory."
done
unset PYTHONHOME PYTHONPATH PIP_TARGET PIP_PREFIX PIP_USER
export PYTHONUTF8=1 PIP_DISABLE_PIP_VERSION_CHECK=1
python="$PWD/.venv/bin/python"
if [[ ! -x $python ]]; then
    [[ ! -e .venv && ! -L .venv ]] || fail "Invalid .venv. Move it aside before retrying. No files were removed."
    if [[ -z $bootstrap ]]; then
        for candidate in python3.13 python3.12 python3; do
            if command -v "$candidate" >/dev/null; then bootstrap=$candidate; break; fi
        done
    fi
    [[ -n $bootstrap ]] || fail "No Python interpreter found. Install Python 3.13 or 3.12 with venv."
    "$bootstrap" -c 'import sys, venv
sys.exit(sys.version_info[:2] not in ((3, 12), (3, 13)) or sys.maxsize <= 2**32)' ||
        fail "Install 64-bit Python 3.13 or 3.12 with venv, or choose it with --python."
    "$bootstrap" -m venv --without-pip .venv
fi

"$python" -c 'import sys
from pathlib import Path
sys.exit(sys.prefix == sys.base_prefix or Path(sys.prefix).resolve() != Path(".venv").resolve()
         or sys.version_info[:2] not in ((3, 12), (3, 13)) or sys.maxsize <= 2**32)' ||
    fail "Expected an isolated 64-bit Python 3.13 or 3.12 environment in .venv."
if [[ $mode == auto ]]; then
    mode=$("$python" -B -c 'from scripts.update_dependencies import selected_mode; print(selected_mode("auto"))')
    if (( ${#optional[@]} )) && [[ $mode != cuda ]]; then
        fail "CUDA was not selected automatically. TensorRT requires --mode cuda."
    fi
fi
printf 'SpaghUI — %s — %s\n' "$PWD" "$mode"

# Debian may ship ensurepip separately. A recent pip can also seed a different interpreter.
if ! "$python" -m pip --version >/dev/null 2>&1; then
    "$python" -m ensurepip --upgrade 2>/dev/null ||
        pip3 --python "$python" install pip ||
        fail "Install the venv package for your Python version (e.g. python3.13-venv) and retry."
fi
export VIRTUAL_ENV="$PWD/.venv"
export PATH="$VIRTUAL_ENV/bin:$PATH"
"$python" -m pip install --upgrade pip setuptools wheel
# A CUDA build can satisfy the same public version pin as the CPU wheel.
if [[ $mode == cpu ]]; then
    "$python" -B - <<'PY'
import subprocess
from importlib.util import find_spec
from scripts.update_dependencies import ROOT, commands, selected_mode
if find_spec("torch") is not None and selected_mode("keep") == "cuda":
    subprocess.run(commands(ROOT, "cpu")[0] + ["--force-reinstall", "--no-deps"], check=True)
PY
fi
"$python" -B scripts/update_dependencies.py --mode "$mode" "${optional[@]}"
mkdir -p models/{diffusion_models,text_encoders,clip,vae,loras,upscale_models,birefnet} data cache
checks=(--mode "$mode")
if [[ $mode == cuda ]]; then
    checks+=(--require-cuda)
else
    "$python" -c 'import torch, sys; sys.exit(torch.version.cuda is not None)' ||
        fail "Expected a CPU build of PyTorch. Check the existing .venv and PyTorch index."
fi
"$python" -B scripts/check_install.py "${checks[@]}"
if ! "$python" -c 'import tkinter' 2>/dev/null; then
    echo "Install the Tk package for your Python version to use the native file chooser."
fi
echo "Installation complete. Run bash scripts/lancer_linux.sh"
