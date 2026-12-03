"""Find LoRA weights and their optional preview and trigger files."""

import json
import re
from collections import Counter
from math import isfinite
from pathlib import Path

from diffusion.values import MODEL_ROOT


LORA_ROOT = MODEL_ROOT / "loras"
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")
TRIGGER_FIELDS = (
    "ss_trigger_words", "trigger_words", "trigger_word",
    "modelspec.trigger_phrase", "modelspec.trigger_phrases", "modelspec.trigger_words",
)
GENERIC_TAGS = {
    "1girl", "1boy", "2girls", "2boys", "solo", "multiple girls", "multiple boys",
    "woman", "man", "girl", "boy", "person", "people", "portrait", "close-up",
    "upper body", "full body", "looking at viewer", "looking away", "smile", "standing",
    "sitting", "indoors", "outdoors", "day", "night", "simple background",
    "white background", "black background", "high quality", "best quality", "masterpiece",
}


def lora_path(name):
    if not isinstance(name, str) or not name or len(name) > 4096:
        raise ValueError("Choose a LoRA file.")
    path = Path(name)
    root = LORA_ROOT.resolve()
    if not path.is_absolute():
        path = (root / path).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Choose a LoRA inside models/loras or use Browse.")
    else:
        path = path.resolve()
    if path.suffix.lower() != ".safetensors" or not path.is_file():
        raise FileNotFoundError(f"LoRA file not found · {name}")
    return path


def list_loras():
    root = LORA_ROOT.resolve()
    names = []
    for folder, directories, files in root.walk():
        directories[:] = [name for name in directories if not (folder / name).is_junction()]
        for name in files:
            file = folder / name
            if file.suffix.lower() == ".safetensors" and not file.is_symlink() and file.is_file():
                names.append(file.relative_to(root).as_posix())
    return sorted(names, key=str.casefold)


def companion(path, extensions):
    stem = path.stem.casefold()
    entries = {file.suffix.casefold(): file for file in path.parent.iterdir()
               if file.stem.casefold() == stem and file.suffix.casefold() in extensions
               and file.is_file() and not file.is_symlink()}
    return next((entries[ext] for ext in extensions if ext in entries), None)


def unique_triggers(tokens):
    seen = set()
    for token in tokens:
        token = " ".join(token.split())
        key = token.casefold()
        if key and key not in seen:
            seen.add(key)
            yield token


def split_triggers(text):
    return (token for line in text.splitlines() if not line.lstrip().startswith("#")
            for token in line.split(","))


def metadata_json(raw):
    try:
        return json.loads(raw)
    except (ValueError, TypeError, RecursionError):
        return raw


def explicit_tokens(value):
    value = metadata_json(value) if isinstance(value, str) else value
    if isinstance(value, str):
        yield from split_triggers(value)
    elif isinstance(value, dict):
        yield from value
    elif isinstance(value, list):
        for item in value:
            yield from explicit_tokens(item)


def tag_totals(data, totals):
    if isinstance(data, dict):
        for tag, count in data.items():
            if isinstance(count, (dict, list)):
                tag_totals(count, totals)
            else:
                try:
                    count = float(count)
                except (ValueError, TypeError, OverflowError):
                    continue
                if isfinite(count) and count > 0:
                    tag = re.sub(r"\s+", " ", tag).strip(" ,")
                    normalized = tag.casefold()
                    if len(tag) > 1 and not tag.isdecimal() and normalized not in GENERIC_TAGS and not normalized.startswith(
                        ("rating:", "score_", "source_")
                    ):
                        totals[tag] += count
    elif isinstance(data, list):
        for item in data:
            tag_totals(item, totals)


def read_triggers(path):
    if file := companion(path, (".txt",)):
        with file.open(encoding="utf-8-sig", errors="replace") as stream:
            trigger = ", ".join(unique_triggers(split_triggers(stream.read(65536))))
        if trigger:
            return trigger, "TXT"
    try:
        from safetensors import SafetensorError, safe_open
    except ImportError:
        return "", "None"
    try:
        with safe_open(path, framework="np") as file:
            metadata = file.metadata() or {}
        for key in TRIGGER_FIELDS:
            triggers = list(unique_triggers(explicit_tokens(metadata.get(key))))[:12]
            if triggers:
                return ", ".join(triggers), "Metadata"
        totals = Counter()
        tag_totals(metadata_json(metadata.get("ss_tag_frequency")), totals)
        triggers = list(unique_triggers(sorted(totals, key=lambda tag: (-totals[tag], tag.casefold()))))[:12]
        if triggers:
            return ", ".join(triggers), "Metadata"
    except (SafetensorError, OSError, RecursionError):
        pass
    return "", "None"
