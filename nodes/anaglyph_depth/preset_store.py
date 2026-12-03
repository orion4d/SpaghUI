"""Read bundled stereo presets and manage local user presets."""

import hashlib
import json
import unicodedata
from pathlib import Path

from local_nodes import _argument
from media_files import component
from workflow_files import LOCK, NameConflict, save

from . import NODE


BUNDLED = Path(__file__).with_name("presets")
PRESETS = BUNDLED.parents[2] / "data" / "presets" / "anaglyph"


def settings(values):
    if not isinstance(values, dict):
        raise ValueError("Invalid preset settings.")
    return {key: _argument(spec, values.get(key, spec["default"])) for key, spec in NODE.fields.items()}


def list_presets():
    result = []
    for directory, bundled in ((BUNDLED, True), (PRESETS, False)):
        for path in sorted(directory.glob("*.json")):
            try:
                if path.is_symlink() or not path.is_file() or path.stat().st_size > 32768:
                    continue
                raw = path.read_bytes()
                payload = json.loads(raw)
                values = settings(payload["values"])
            except (OSError, ValueError, TypeError, KeyError, OverflowError):
                continue
            result.append({"name": path.stem, "values": values, "bundled": bundled,
                           "version": hashlib.sha256(raw).hexdigest()})
    return sorted(result, key=lambda preset: preset["name"].casefold())


def update(payload):
    name = payload.get("name")
    if not isinstance(name, str):
        raise ValueError("Enter a preset name.")
    name = component(unicodedata.normalize("NFC", name.strip()))
    if name.lower().endswith(".json"):
        name = component(name[:-5].rstrip())
    if any(path.stem.casefold() == name.casefold() for path in BUNDLED.glob("*.json")):
        raise ValueError("Choisis un autre nom pour ton preset personnel.")
    expected = payload.get("version")
    if payload.get("action") == "save":
        values = settings(payload.get("values"))
        result = save(PRESETS, name, {"name": name, "version": 2, "node": "anaglyph_depth", "values": values},
                      expected)
        return {"name": result["name"], "values": values, "bundled": False, "version": result["version"]}
    if payload.get("action") != "delete":
        raise ValueError("Action de preset inconnue.")
    with LOCK:
        path = PRESETS / f"{name}.json"
        if PRESETS.resolve() != PRESETS.parent.resolve() / PRESETS.name or path.is_symlink() or not path.is_file():
            raise ValueError("Custom preset not found.")
        with path.open("rb") as file:
            version = hashlib.file_digest(file, "sha256").hexdigest()
        if expected != version:
            raise NameConflict(name, version)
        path.unlink()
    return {"name": name}
