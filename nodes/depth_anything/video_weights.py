"""Resolve video checkpoints and upgrade only the original local DEV1 download."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from model_paths import MODEL_ROOT, resolve_model
from studio_log import log

from . import VIDEO

_LEGACY = VIDEO.replace(".safetensors", ".pth")
_PTH_HASH = "13379300b739e659f076a59d52e9801bd8d38c541a7e71f73bbca4dcfb013609"
_SAFE_HASH = "85c583474dcafda4d417776431343afcdfdfc97952d8ec00029d3452c55a05a2"


def _digest(path, check):
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
            check()
            digest.update(chunk)
    return digest.hexdigest()


def _upgrade(old, target, check):
    # No writes at discovery or in shared libraries. Keep the original file,
    # out of the upscaler list, only after proving the conversion is identical.
    from spaghui_app.model_manager import publish

    backup = target.with_suffix(".pth.dev1")
    if target.resolve() != target or backup.exists():
        return
    if not target.exists():
        import torch
        from safetensors.torch import save

        check()
        data = save(torch.load(old, map_location="cpu", weights_only=True))
        if sha256(data).hexdigest() != _SAFE_HASH:
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as temp:
            part = Path(temp) / "video.part"
            part.write_bytes(data)
            publish(part, target)
    if _digest(target, check) == _SAFE_HASH:
        publish(old, backup)
        log.info("Video Depth Anything · local DEV1 model upgraded · backup %s", backup)


def resolve(path, check):
    name = path.strip().replace("\\", "/")
    if name in (VIDEO, _LEGACY, "upscale_models/" + _LEGACY):
        file = resolve_model("diffusion_models", VIDEO)
        old = resolve_model("upscale_models", _LEGACY)
        if old.is_file() and old == MODEL_ROOT / "upscale_models" / _LEGACY:
            local = MODEL_ROOT / "diffusion_models" / VIDEO
            if (not file.exists() or file == local) and _digest(old, check) == _PTH_HASH:
                try:
                    _upgrade(old, local, check)
                except (OSError, ValueError, RuntimeError) as error:
                    log.warning("Video Depth Anything · could not upgrade DEV1 weights · %s", error)
        if not file.is_file() and old.is_file():
            file = old
    elif name.startswith(("diffusion_models/", "upscale_models/")):
        folder, name = name.split("/", 1)
        file = resolve_model(folder, name)
    else:
        file = resolve_model("diffusion_models", name)
        if not file.is_file():
            file = resolve_model("upscale_models", name)
    if not file.is_file():
        raise ValueError(f"Missing {file.name}. Download the Small model in Models → Video Depth Anything.")
    if file.suffix.lower() == ".pth":
        if _digest(file, check) != _PTH_HASH:
            raise ValueError("Select the original Video Depth Anything Small .pth or the new SafeTensors model.")
    elif file.suffix.lower() != ".safetensors":
        raise ValueError("Choose compatible Video Depth Anything Small weights from Models.")
    return file
