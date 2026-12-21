"""Use the native diffusion model library and accept older ControlNet layouts."""
from pathlib import Path

from model_paths import read_settings, resolve_model


def resolve_weights(value, folder="controlnet"):
    value = value.strip()
    if not value:
        raise ValueError("Choose a weights file.")
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()

    # Resolve exactly what the checkpoint picker and Model Manager selected.
    data = read_settings()
    selected = resolve_model("diffusion_models", value, data=data)
    if selected.is_file():
        return selected

    # Older workflows used bare names relative to a dedicated top-level folder.
    # Conversely a new workflow can still use weights installed in that folder.
    aliases = ("controlnet", "control_net") if folder == "controlnet" else (folder,)
    relative = Path(value.replace("\\", "/"))
    if relative.parts and relative.parts[0] in aliases:
        relative = Path(*relative.parts[1:])
    # Check both local spellings before consulting a shared library.
    local = {"root": "", "folders": {}}
    for settings in (local, data) if data != local else (local,):
        for alias in aliases:
            legacy = resolve_model(alias, relative, data=settings)
            if legacy.is_file():
                return legacy
    return resolve_model("diffusion_models", Path(folder) / relative, data=data)
