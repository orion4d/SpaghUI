"""Find local weights without writing to the shared models directory."""
import json
from pathlib import Path
import subprocess
import sys
import threading

from app_paths import PROJECT_ROOT, APP_ROOT

MODEL_ROOT = PROJECT_ROOT / "models"
DEFAULT_ROOT = MODEL_ROOT / "BiRefNet"
_PICKER = threading.Lock()


def model_list():
    entries = {}
    for folder in (DEFAULT_ROOT, MODEL_ROOT, MODEL_ROOT / "RMBG" / "BiRefNet"):
        if not folder.is_dir():
            continue
        for path in folder.glob("*.safetensors"):
            if not path.is_file() or not any(word in path.stem.lower() for word in ("birefnet", "lucida")):
                continue
            relative = path.relative_to(MODEL_ROOT).as_posix()
            # Prefer the canonical models/BiRefNet copy when other packs duplicate it.
            entries.setdefault(path.name.lower(), {"path": relative, "name": path.name})
    return sorted(entries.values(), key=lambda entry: (entry["name"].casefold() != "birefnet-general.safetensors",
                                                       entry["name"].casefold()))


def model_path(value=""):
    if not isinstance(value, str) or len(value) > 4096:
        raise ValueError("Choose a local BiRefNet .safetensors file.")
    if not value.strip():
        available = model_list()
        if not available:
            raise ValueError("No BiRefNet weights found. Put .safetensors files in models/BiRefNet or use Browse.")
        value = available[0]["path"]
    path = Path(value.strip()).expanduser()
    if not path.is_absolute():
        path = MODEL_ROOT / path
        if not path.resolve().is_relative_to(MODEL_ROOT.resolve()):
            raise ValueError("Choose a model inside models, or use an absolute file path.")
    if path.suffix.lower() != ".safetensors" or not path.is_file():
        raise ValueError(f"BiRefNet model not found: {path}")
    return path.resolve()


def pick_model(value):
    if not _PICKER.acquire(blocking=False):
        raise ValueError("A BiRefNet file picker is already open.")
    try:
        try:
            initial = model_path(value).parent
        except ValueError:
            initial = DEFAULT_ROOT if DEFAULT_ROOT.is_dir() else MODEL_ROOT
        result = subprocess.run(
            [sys.executable, str(APP_ROOT / "pick_directory.py"), str(initial),
             "Choose BiRefNet weights", "checkpoint"], capture_output=True, text=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if result.returncode:
            raise ValueError("Could not open the file picker.")
        chosen = json.loads(result.stdout)
        return {"path": str(model_path(chosen))} if chosen else {"path": None}
    finally:
        _PICKER.release()
