"""Typed values and finite, lazy sequences passed through the graph."""

import math
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Callable

from PIL import Image
from sound_values import Audio
from diffusion.seedvr2 import SeedVR2Conditioning
from diffusion.values import QwenCheckpoint, QwenConditioning, QwenLatent, QwenModels
from diffusion.minimax_h3.values import AVLatent
from diffusion.minimax_h3.reference_input import VideoReferenceFile


@dataclass(frozen=True)
class UpscaleModel:
    # Cache only the file identity in the graph, never a GPU allocation.
    path: Path
    fingerprint: tuple


class InactiveOutput(ValueError):
    pass


@dataclass
class DeferredOutput:
    produce: Callable[[], object]

    @cached_property
    def value(self):
        return self.produce()


def resolve_output(value):
    if isinstance(value, DeferredOutput):
        value = value.value
    if isinstance(value, InactiveOutput):
        raise value
    return value


@dataclass(frozen=True)
class ImageComparison:
    a: Image.Image
    b: Image.Image


@dataclass(frozen=True, eq=False)
class Lut3D:
    table: object
    minimum: tuple[float, float, float] = (0, 0, 0)
    maximum: tuple[float, float, float] = (1, 1, 1)


@dataclass(frozen=True)
class Series:
    length: int
    item: Callable[[int], object]

    def __iter__(self):
        return (self.item(index) for index in range(self.length))


def kind_of(value):
    if isinstance(value, UpscaleModel):
        return "upscale_model"
    if isinstance(value, VideoReferenceFile):
        return "video"
    if isinstance(value, Audio):
        return "audio"
    if isinstance(value, Image.Image):
        return "image"
    if isinstance(value, Lut3D):
        return "lut"
    if isinstance(value, QwenModels):
        return "diffusion_models"
    if isinstance(value, QwenCheckpoint):
        return value.kind
    if isinstance(value, (QwenConditioning, SeedVR2Conditioning)):
        return "conditioning"
    if isinstance(value, (QwenLatent, AVLatent)):
        return "latent"
    if isinstance(value, Path):
        return "directory"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "text"
    if isinstance(value, dict) and value.get("kind") in {"grayscale", "rgb", "rgba"}:
        return "color"
    if isinstance(value, dict) and value.get("kind") == "color_fx":
        return "color_fx"
    return None


def check_type(value, accepted):
    if isinstance(value, Series):
        return Series(value.length, lambda index: check_type(value.item(index), accepted))
    if kind_of(value) not in accepted:
        raise ValueError(f"Expected a value of type {' / '.join(accepted)}.")
    return value


def json_value(value):
    if isinstance(value, UpscaleModel):
        return "Upscale model · " + value.path.name
    if isinstance(value, VideoReferenceFile):
        return "Video reference · " + value.path.name
    if isinstance(value, QwenModels):
        return "Qwen Image 2.1 Turbo INT8 ConvRot"
    if isinstance(value, QwenCheckpoint):
        return value.path.name
    if isinstance(value, QwenConditioning):
        label = {"ltx25": "LTX-2.5", "relayvsr": "RelayVSR", "wan22": "Wan 2.2", "zimage": "Z-Image", "moss": "MOSS-Image", "krea2": "Krea 2", "minimax_h3": "MiniMax H3"}.get(value.family, "Qwen")
        if value.family == "minimax_h3" and value.embeddings is None:
            return "MiniMax H3 Ref2VA conditioning · prepared at sampling"
        return f"{label} conditioning · {value.embeddings.shape[1]} tokens"
    if isinstance(value, SeedVR2Conditioning):
        return "SeedVR2 positive conditioning" if value.positive else "SeedVR2 negative conditioning"
    if isinstance(value, AVLatent):
        g = value.geometry
        return f"MiniMax H3 AV latent · {g.width} × {g.height} · {g.frames} frames"
    if isinstance(value, QwenLatent):
        if value.family == "relayvsr":
            return f"RelayVSR x{value.scale} · {value.width} × {value.height} · {len(value.indices)} keyframes"
        if value.family == "ltx25":
            geometry = getattr(value, "geometry", None)
            duration = f" · {geometry.frames} frames" if geometry else ""
            return f"LTX-2.5 AV latent · {value.width} × {value.height}{duration}"
        if value.family == "wan22" and hasattr(value, "frames"):
            return f"Wan 2.2 latent · {value.width} × {value.height} · {value.frames} frames"
        label = {"seedvr2": "SeedVR2", "krea2": "Krea 2", "zimage": "Z-Image", "moss": "MOSS-Image"}.get(value.family, "Qwen")
        return f"{label} latent · {value.width} × {value.height}"
    if isinstance(value, Lut3D):
        return f"LUT 3D · {value.table.shape[0]}³"
    if isinstance(value, Audio):
        return f"Audio {value.rate} Hz · {value.samples.shape[1] / value.rate:.2f} s"
    if isinstance(value, Image.Image):
        return f"Image {value.width} × {value.height}"
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return "NaN" if math.isnan(value) else ("∞" if value > 0 else "−∞")
    return value
