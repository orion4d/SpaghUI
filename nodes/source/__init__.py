import hashlib
import io
import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import ExifTags, Image, ImageDraw

import imaging
from color_models import alpha_channel
from nodes import Node

ASSETS = Path(__file__).resolve().parents[2] / "data" / "assets"
ASSET_ID = re.compile(r"[a-f0-9]{64}")


def make_sample():
    width, height = 768, 528
    image = Image.new("RGBA", (width, height))
    draw = ImageDraw.Draw(image)
    for y in range(height):
        ratio = y / height
        draw.line((0, y, width, y), fill=(int(27 + 199 * ratio), int(42 + 88 * ratio),
                                        int(78 + 31 * ratio), 255))
    draw.ellipse((465, 77, 591, 203), fill=(249, 201, 143))
    draw.polygon([(0, 380), (104, 247), (180, 312), (300, 158), (435, 339),
                  (534, 252), (768, 382), (768, 528), (0, 528)], fill=(76, 89, 112))
    draw.polygon([(0, 407), (120, 340), (218, 394), (374, 295), (515, 382),
                  (630, 315), (768, 372), (768, 528), (0, 528)], fill=(43, 59, 76))
    draw.polygon([(0, 443), (155, 399), (273, 449), (433, 416), (608, 458),
                  (768, 401), (768, 528), (0, 528)], fill=(26, 38, 49))
    for index in range(8):
        draw.line((478 - index * 16, 429 + index * 11, 550 + index * 14, 429 + index * 11),
                  fill=(106 + 7 * index, 111 + 6 * index, 120 + 3 * index), width=2)
    return image


DEMO = make_sample()


def load_asset(asset):
    if not isinstance(asset, str) or not ASSET_ID.fullmatch(asset):
        raise ValueError("Invalid image ID.")
    path = ASSETS / (asset + ".tif")
    if not path.is_file():
        path = path.with_suffix(".png")
    if not path.is_file():
        raise ValueError("The local image is missing. Import it again in Load Image.")
    return imaging.decode(path.read_bytes())


def process(params):
    asset = params.get("asset", "demo")
    if asset is None:
        raise ValueError("Drop an image onto Load Image or click its preview to browse.")
    demo = asset == "demo"
    image = DEMO if demo else load_asset(asset)
    sidecar = ASSETS / (asset + ".json")
    metadata = sidecar.read_text(encoding="utf-8") if not demo and sidecar.is_file() else ""
    mask = alpha_channel(image)
    if mask is None:
        mask = Image.new("L", image.size, 255)
    return {
        "out": image, "out_name": params.get("label") or ("Sample Image" if demo else ""),
        "out_folder": "" if demo else params.get("directory") or str(ASSETS),
        "out_metadata": metadata, "out_mask": mask,
        "out_width": image.width, "out_height": image.height,
    }


def read_metadata(raw):
    def readable(value):
        if isinstance(value, bytes):
            return value[:32768].decode("utf-8", errors="replace").strip("\0")
        if isinstance(value, (list, tuple)):
            return [readable(item) for item in value[:64]]
        if isinstance(value, (int, str, bool)):
            return value[:65536] if isinstance(value, str) else value
        return str(value)[:8192]

    with Image.open(io.BytesIO(raw)) as original:
        original.load()
        ignored = {"exif", "icc_profile", "transparency", "jfif", "jfif_unit", "jfif_density"}
        fields = {name: readable(value) for name, value in original.info.items() if name not in ignored}
        fields.update({name: readable(value) for name, value in getattr(original, "text", {}).items()})
        try:
            exif = original.getexif()
            tags = {ExifTags.TAGS.get(key, str(key)): readable(val) for key, val in exif.items()
                    if key not in (34665, 34853, 40965) and not isinstance(val, bytes)}
            for kind in (34665, 34853):
                if kind in exif:
                    names = ExifTags.GPSTAGS if kind == 34853 else ExifTags.TAGS
                    tags.update({names.get(key, str(key)): readable(val) for key, val in exif.get_ifd(kind).items()
                                 if not isinstance(val, bytes) or key in (270, 37510)})
            if tags:
                fields["EXIF"] = tags
        except (OSError, ValueError, TypeError, SyntaxError):
            pass
    metadata = {}
    budget = 192 * 1024
    for name, value in fields.items():
        size = len(json.dumps({name: value}, ensure_ascii=False))
        if size <= budget:
            metadata[name] = value
            budget -= size
    return json.dumps(metadata, ensure_ascii=False, indent=2) if metadata else ""


def store_asset(raw):
    image = imaging.decode(raw)
    asset = hashlib.sha256(raw).hexdigest()
    ASSETS.mkdir(parents=True, exist_ok=True)
    cmyk = image.mode == "CMYK"
    path = ASSETS / (asset + (".tif" if cmyk else ".png"))
    if not path.exists():
        with NamedTemporaryFile(dir=ASSETS, delete=False) as temporary:
            temp_path = Path(temporary.name)
        try:
            if cmyk:
                image.save(temp_path, format="TIFF", icc_profile=image.info.get("icc_profile"))
            else:
                image.save(temp_path, format="PNG", compress_level=3)
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)
    sidecar = ASSETS / (asset + ".json")
    if not sidecar.exists():
        metadata = read_metadata(raw)
        if metadata:
            with NamedTemporaryFile(dir=ASSETS, delete=False) as temporary:
                temp_path = Path(temporary.name)
                temporary.write(metadata.encode("utf-8"))
            try:
                temp_path.replace(sidecar)
            finally:
                temp_path.unlink(missing_ok=True)
    return {"asset": asset, "width": image.width, "height": image.height}


NODE = Node("Ouvrir image", "▧", "Entrées et sorties", process, ports=(), editor="asset",
            outputs=(("out", "Image"), ("out_name", "Nom de l’image"), ("out_folder", "Dossier de l’image"),
                     ("out_metadata", "Métadonnées"), ("out_mask", "Masque"),
                     ("out_width", "Width"), ("out_height", "Height")),
            output_types={"out_name": "text", "out_folder": "text", "out_metadata": "text",
                          "out_width": "number", "out_height": "number"})

from dataclasses import replace
NODE = replace(NODE, preview_provider=True)
