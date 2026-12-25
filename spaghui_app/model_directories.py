"""Per-engine model folders and lookup in the shared upscale library."""
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import model_paths
from studio_log import log


def scan_models(directory, extensions):
    directory = directory.resolve()
    if not directory.is_dir():
        raise ValueError("The model directory could not be found. Choose an existing directory.")
    return sorted(
        (file.name for file in directory.iterdir()
         if file.suffix.lower() in extensions and file.is_file()
         and file.resolve().parent == directory),
        key=str.casefold,
    )


class ModelDirectories:
    """Use the server's live directory map and lock, including during cache invalidation."""

    def __init__(self, formats, configured, root, settings, run_lock):
        self.formats = formats
        self.configured = configured
        self.root = root
        self.settings = settings
        self.run_lock = run_lock

    def read(self):
        directories = dict.fromkeys(self.formats)
        try:
            saved = json.loads(self.settings.read_text(encoding="utf-8"))
            if not isinstance(saved, dict):
                raise ValueError("Invalid settings format.")
        except FileNotFoundError:
            return directories
        except (OSError, ValueError) as exc:
            log.warning("Could not read the model directory setting · %s", exc)
            return directories
        for kind, spec in self.formats.items():
            key = spec.settings_key
            if isinstance(saved.get(key), str) and Path(saved[key]).is_absolute():
                directories[kind] = Path(saved[key])
        return directories

    def default_directory(self, kind):
        if kind == "load_upscale_model":
            return model_paths.preferred_directory("upscale_models")
        return self.root

    def directory(self, kind):
        return self.configured[kind] or self.default_directory(kind)

    def inventory(self):
        models = {}
        library = None
        for kind in self.configured:
            directory = self.directory(kind)
            extensions = self.formats[kind].extensions
            entry = {"directory": str(directory), "files": [], "error": None}
            try:
                entry["files"] = scan_models(directory, extensions)
            except (ValueError, OSError, RuntimeError) as exc:
                entry["error"] = str(exc)
            if kind in {"pytorch", "load_upscale_model"}:
                # Keep custom directories first, with an explicit library path for collisions.
                try:
                    if library is None:
                        data = model_paths.read_settings()
                        library = model_paths.list_models("upscale_models", extensions, data=data)
                    local = set(entry["files"])
                    for name in library:
                        if name not in local:
                            entry["files"].append(name if "/" not in name else "upscale_models/" + name)
                        elif model_paths.resolve_model("upscale_models", name, data=data) != (directory / name).resolve():
                            entry["files"].append("upscale_models/" + name)
                except (ValueError, OSError, RuntimeError) as exc:
                    entry["error"] = str(exc)
            models[kind] = entry
        return models

    def save(self, kind, value):
        if value is None:
            directory = None
        else:
            if not isinstance(value, str) or not value.strip().strip('"'):
                raise ValueError("Enter the full path to the model directory.")
            directory = Path(value.strip().strip('"')).expanduser()
            if not directory.is_absolute():
                raise ValueError("Enter an absolute directory path.")
        scan_models(directory or self.default_directory(kind), self.formats[kind].extensions)
        with self.run_lock:
            directories = {**self.configured, kind: directory}
            self.settings.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=self.settings.parent, delete=False) as temporary:
                temp_path = Path(temporary.name)
            try:
                saved = {spec.settings_key: str(directories[engine]) if directories[engine] else None
                         for engine, spec in self.formats.items()}
                temp_path.write_text(json.dumps(saved, indent=2), encoding="utf-8")
                temp_path.replace(self.settings)
            finally:
                temp_path.unlink(missing_ok=True)
            if self.configured[kind] != directory:
                self.formats[kind].clear_cache()
            self.configured[kind] = directory
            return self.inventory()

    def resolve(self, kind, name):
        spec = self.formats[kind]
        if kind in {"pytorch", "load_upscale_model"} and isinstance(name, str) and Path(name).suffix.lower() in spec.extensions:
            relative = name.removeprefix("upscale_models/")
            if relative != name or (Path(name).name == name and not (self.directory(kind) / name).is_file()):
                if not Path(relative).expanduser().anchor and ".." not in Path(relative).parts:
                    candidate = model_paths.resolve_model("upscale_models", relative)
                    if candidate.is_file() and any(candidate.is_relative_to(root) for root in model_paths.roots("upscale_models")):
                        return candidate
        if not isinstance(name, str) or Path(name).name != name or Path(name).suffix.lower() not in spec.extensions:
            raise ValueError(f"Select a compatible file in the {spec.name} node properties.")
        directory = self.directory(kind).resolve()
        path = (directory / name).resolve()
        if path.parent != directory or not path.is_file():
            raise ValueError(f"File {name} was not found in the selected {spec.name} directory.")
        return path
