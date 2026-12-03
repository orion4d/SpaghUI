"""Build a local node from its port and control definitions."""

import json
import math
from pathlib import Path

from cv2 import error as ImageProcessingError
from PIL import Image, ImageChops

from nodes import Node, english_label


def _argument(spec, value):
    kind = spec["kind"]
    label = english_label(spec["label"])
    if value is None and spec["optional"]:
        return None
    if kind == "number":
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"{label} must be a finite number.")
        low, high = spec["minimum"], spec["maximum"]
        if low is not None:
            value = max(low, value)
        if high is not None:
            value = min(high, value)
        return round(value) if spec["step"] == 1 else float(value)
    if kind == "image":
        if isinstance(value, Image.Image):
            channels = spec.get("channels")
            if channels and len(value.getbands()) not in channels:
                if 3 in channels and (value.mode == "L" or value.mode == "RGBA" and value.getchannel("A").getextrema() == (255, 255)):
                    return value.convert("RGB")
                if 1 in channels and value.mode in {"RGB", "RGBA"}:
                    red, green, blue = value.convert("RGB").split()
                    opaque = value.mode == "RGB" or value.getchannel("A").getextrema() == (255, 255)
                    if opaque and not (ImageChops.difference(red, green).getbbox() or ImageChops.difference(red, blue).getbbox()):
                        return red
                if 4 in channels and value.mode in {"L", "RGB"}:
                    return value.convert("RGBA")
                raise ValueError(f"{label} attend {', '.join(map(str, channels))} canal(aux).")
            return value
        if spec.get("acceptsColor") and isinstance(value, (str, dict)):
            return value
        raise ValueError(f"{label} attend une image.")
    if kind == "select" and any(type(value) is type(option) and value == option for option, _ in spec["options"]):
        return value
    if kind in {"text", "file"} and isinstance(value, str):
        if spec.get("maximumLength") is not None and len(value) > spec["maximumLength"]:
            raise ValueError(f"{label} est trop long.")
        return value
    if kind == "boolean" and isinstance(value, bool):
        return value
    if kind == "color" and isinstance(value, (str, dict)):
        return value
    raise ValueError(f"Invalid value for {label}.")


def define(filename, operation, *, preserve_color_model=False):
    metadata = json.loads(Path(filename).with_name("definition.json").read_text(encoding="utf-8"))
    inputs, outputs = metadata["inputs"], metadata["outputs"]
    fields, ports, types, accepted, optional = {}, [], {}, {}, set()
    arguments = []
    for spec in inputs:
        key = f'in_{spec["id"]}'
        kind = spec["kind"]
        arguments.append((key, spec))
        if kind != "image":
            fields[key] = spec
        if kind == "image" or (kind != "select" and spec.get("connectable")):
            ports.append((key, spec["label"]))
            types[key] = kind
            if spec.get("acceptsColor"):
                accepted[key] = ("image", "color")
            if spec["optional"] or kind != "image":
                optional.add(key)

    keys = ["out"] if len(outputs) == 1 else [f'out_{spec["id"]}' for spec in outputs]

    def process(params, *values):
        connected = {key: value for (key, _), value in zip(ports, values, strict=True) if value is not None}
        args = [_argument(spec, connected.get(key, params.get(key, spec.get("default")))) for key, spec in arguments]
        try:
            result = operation(*args)
        except ImageProcessingError as exc:
            raise ValueError(f"Image processing failed. {exc.err or exc}") from exc
        return dict(zip(keys, [result] if len(keys) == 1 else result, strict=True))

    return Node(metadata["name"], "▦", metadata["category"], process, ports=tuple(ports), fields=fields,
                outputs=tuple((key, spec["label"]) for key, spec in zip(keys, outputs, strict=True)),
                port_types=types, output_types={key: spec["kind"] for key, spec in zip(keys, outputs, strict=True)},
                accepted_port_types=accepted, optional_ports=frozenset(optional), preserve_mode=True,
                group=metadata.get("group"), description=metadata.get("description", ""),
                preserve_color_model=preserve_color_model)
