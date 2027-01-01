"""Adapt the imported media algorithms to Orion's typed node interface."""

import importlib
import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

from media_files import ACTIVE, component, read_file, subfolder, temporary_exports
from raster import size_ok
from sound_values import Audio
from utility_fields import choice, control, flag, number, slot, utility


TYPES = {"IMAGE": "image", "AUDIO": "audio", "STRING": "text", "INT": "number",
         "FLOAT": "number", "BOOLEAN": "boolean"}
READ_PATHS = {"input_path", "video_path", "folder_path", "diceware_wordlist_path", "file"}


def input_control(key, entry, optional, text_limit=None):
    kind = entry[0]
    options = entry[1] if len(entry) == 2 else {}
    label = key.replace("_", " ").capitalize()
    if isinstance(kind, list):
        return choice(key, label, options.get("default", kind[0]), [(item, item) for item in kind])
    if kind in ("IMAGE", "AUDIO"):
        return slot(key, label, TYPES[kind], optional=optional)
    if kind == "BOOLEAN":
        return flag(key, label, options.get("default", False))
    if kind in {"INT", "FLOAT"}:
        minimum = options.get("min")
        maximum = options.get("max")
        if key in {"width", "height", "min_size", "target_width", "target_height", "force_size", "size_px", "size"}:
            maximum = min(maximum or 4800, 4800)
        if maximum and maximum > 2**53 - 1:
            maximum = 2**53 - 1
        return number(key, label, options.get("default", 0), minimum=minimum, maximum=maximum,
                      step=1 if kind == "INT" else "any")
    if key in READ_PATHS:
        accept = ".txt" if key == "diceware_wordlist_path" else ".avi,.mp4,.mov,.mkv,.webm"
        return replace(control(key, label, "file", "", socket=key not in {"file", "diceware_wordlist_path"},
                               accept=accept), kind="text")
    return control(key, label, "text", options.get("default", "" if not optional else None),
                   multiline=options.get("multiline", False), password=options.get("password", False),
                   maximumLength=text_limit or 44 * 1024 * 1024)


def incoming(key, value, kind, writing):
    if value is None:
        return value
    if kind in ("IMAGE", "AUDIO"):
        import torch

        if kind == "AUDIO":
            return {"sample_rate": value.rate, "waveform": torch.from_numpy(value.samples.copy()).unsqueeze(0)}
        mode = value.mode if value.mode in {"RGB", "RGBA"} else "RGB"
        return torch.from_numpy(np.asarray(value.convert(mode), dtype=np.float32) / 255).unsqueeze(0)
    if key in READ_PATHS and value:
        return read_file(value)
    if writing and key in {"filename", "filename_prefix", "extension"}:
        return component(value)
    if writing and key == "sub_folder":
        return subfolder(value)
    return value


def outgoing(value, kind):
    if value is None:
        return None
    if kind == "IMAGE":
        pixels = value.detach().cpu().numpy()
        if pixels.ndim == 4 and pixels.shape[0] == 1:
            pixels = pixels[0]
        if pixels.ndim != 3 or pixels.shape[2] not in (1, 3, 4):
            raise ValueError("This node expects a single image output.")
        size_ok(pixels.shape[1], pixels.shape[0])
        image = np.rint(np.clip(pixels, 0, 1) * 255).astype(np.uint8)
        return Image.fromarray(image[..., 0] if image.shape[2] == 1 else image)
    if kind == "AUDIO":
        data = value["waveform"].detach().cpu().numpy()
        return Audio(np.asarray(data[0] if data.ndim == 3 else data, dtype=np.float32), value["sample_rate"])
    if isinstance(value, np.generic):
        value = value.item()
    stage = ACTIVE.get()
    if kind == "STRING" and isinstance(value, str) and stage is not None:
        prefix = str(stage) + os.sep
        if value.startswith(prefix):
            return Path(value).relative_to(stage).as_posix()
    return value


def define(filename, *, native_audio=False, text_limits=None):
    """Native audio codecs can use Audio directly without copying it into a tensor."""
    text_limits = text_limits or {}
    spec = json.loads(Path(filename).with_name("definition.json").read_text(encoding="utf-8"))
    entries = [(key, entry, optional) for group in ("required", "optional") for key, entry in spec["inputs"].get(group, {}).items()
               for optional in [group == "optional"]]
    fields = tuple(input_control(key, entry, optional, text_limits.get(key)) for key, entry, optional in entries)
    result_types = spec["returns"] or ["STRING"]
    labels = spec.get("labels") or ["Résultat"] * len(result_types)
    outputs = tuple(("out" if len(result_types) == 1 else f"out_{idx}", label.replace("_", " ").capitalize(), TYPES[kind])
                    for idx, (kind, label) in enumerate(zip(result_types, labels, strict=True)))
    writing = spec.get("writes", False)

    def process(*values):
        args = {key: value if native_audio and entry[0] == "AUDIO" else incoming(key, value, entry[0], writing)
                for (key, entry, _), value in zip(entries, values, strict=True)}
        if "save_stego_image" in args and ACTIVE.get() is None:
            args["save_stego_image"] = False
        with temporary_exports():
            try:
                implementation = importlib.import_module(spec["module"])
                node = getattr(implementation, spec["class"])()
                result = getattr(node, spec["method"])(**args)
            except (ArithmeticError, TypeError, KeyError, ImportError) as exc:
                raise ValueError(str(exc)) from exc
            if isinstance(result, dict) and result.get("ui", {}).get("text"):
                raise ValueError(str(result["ui"]["text"][0]))
            if not spec["returns"]:
                return "Export ready."
            if isinstance(result, dict):
                result = result.get("result", ())
            if len(result) != len(result_types):
                raise ValueError("Incomplete result.")
            values = tuple(value if native_audio and kind == "AUDIO" else outgoing(value, kind)
                           for value, kind in zip(result, result_types, strict=True))
        return values[0] if len(values) == 1 else values

    return utility(spec["name"], spec["group"], process, fields, outputs, category="Secret Agent",
                   run_target=spec.get("run_target", False), volatile=spec.get("volatile", False) or writing)
