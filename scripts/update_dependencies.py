"""Install the single requirements.txt into this interpreter's virtual environment."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

def specification(root):
    text = (root / "requirements.txt").read_text(encoding="utf-8")
    versions = dict(re.findall(r"(?m)^(torch|torchvision)==([^\s;]+)", text))
    if set(versions) != {"torch", "torchvision"}:
        raise ValueError("requirements.txt must pin torch and torchvision.")
    index = re.search(r"(?m)^# cuda-index:\s*(https://download\.pytorch\.org/whl/[a-z0-9]+)\s*$", text)
    optional = re.findall(r"(?m)^# optional-tensorrt:\s*([A-Za-z0-9_.-]+==[^\s;]+)", text)
    return versions, index.group(1) if index else "https://download.pytorch.org/whl/cu132", optional

def selected_mode(mode):
    if mode in ("cuda", "cpu"):
        return mode
    try:
        build = importlib.metadata.version("torch").partition("+")[2]
        return "cuda" if build.startswith("cu") else "cpu"
    except importlib.metadata.PackageNotFoundError:
        if shutil.which("nvidia-smi"):
            result = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                    capture_output=True, timeout=15)
            if result.returncode == 0:
                return "cuda"
        return "cpu"

def commands(root, mode, tensorrt=False):
    versions, cuda_index, optional = specification(root)
    index = cuda_index if mode == "cuda" else "https://download.pytorch.org/whl/cpu"
    base = [sys.executable, "-m", "pip", "install"]
    result = [base + ["--upgrade", "torch==" + versions["torch"], "torchvision==" + versions["torchvision"],
                     "--index-url", index],
              base + ["-r", str(root / "requirements.txt")]]
    try:
        importlib.metadata.version("tensorrt")
        tensorrt = True
    except importlib.metadata.PackageNotFoundError:
        pass
    if tensorrt:
        if mode != "cuda":
            raise ValueError("TensorRT requires CUDA.")
        if not optional:
            raise ValueError("No optional TensorRT dependencies are declared in requirements.txt.")
        result.append(base + optional)
    result.append([sys.executable, "-m", "pip", "check"])
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("keep", "auto", "cuda", "cpu"), default="keep")
    parser.add_argument("--tensorrt", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if sys.prefix == sys.base_prefix:
        raise ValueError("Activate the SpaghUI venv or use its python.exe first.")
    mode = selected_mode(args.mode)
    planned = commands(ROOT, mode, args.tensorrt)
    if args.dry_run:
        print(json.dumps({"mode": mode, "commands": planned}, indent=2))
        return 0
    print(f"Updating dependencies in {sys.prefix} ({mode})", flush=True)
    for command in planned:
        subprocess.run(command, cwd=ROOT, check=True)
    return 0

if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"Dependency update failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
