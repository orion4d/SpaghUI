"""MaskPro for SpaghUI. White in the editor removes pixels, white at the port keeps them."""
import base64
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from PIL import Image, ImageOps

from app_paths import PROJECT_ROOT
from node_extensions import MAX_PIXELS, Routes, web
from nodes import Node

ROUTES = Routes()
ROOT = PROJECT_ROOT / "data" / "maskpro"
PROJECTS = ROOT / "projects"
BRUSHES = ROOT / "brushes"


def project_dir(key):
    if not isinstance(key, str) or not re.fullmatch(r"[a-f0-9]{64}", key):
        raise ValueError("Invalid MaskPro project ID.")
    path = PROJECTS / key
    if not path.is_dir():
        raise ValueError("MaskPro project missing. Restore data/maskpro/projects or clear the saved mask.")
    return path


def png(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def read_png(raw):
    with Image.open(io.BytesIO(raw), formats=["PNG"]) as image:
        if image.width * image.height > MAX_PIXELS or image.is_animated:
            raise ValueError("MaskPro requires a single PNG of up to 40 megapixels.")
        image.load()
        return image.copy()


def save_project(project, paint):
    if not isinstance(project, dict) or project.get("version") != 2 or (
        project.get("width"), project.get("height")
    ) != paint.size:
        raise ValueError("Invalid MaskPro project or mask dimensions.")
    layers = project.get("layers")
    if not isinstance(layers, list) or not layers or not all(isinstance(item, dict) for item in layers):
        raise ValueError("Missing MaskPro layers.")
    if layers[0].get("id") != "background":
        raise ValueError("Missing MaskPro background.")
    for layer in layers[1:]:
        if layer.get("type") == "pixel":
            pixels = layer.get("pixels")
            if not isinstance(pixels, str) or len(base64.b64decode(pixels, validate=True)) != paint.width * paint.height:
                raise ValueError("Invalid MaskPro pixel layer.")
        elif layer.get("type") != "path" or not isinstance(layer.get("paths"), list):
            raise ValueError("Invalid MaskPro vector layer.")

    raw = json.dumps(project, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    mask = png(paint.convert("L"))
    digest = hashlib.sha256(raw)
    digest.update(mask)
    key = digest.hexdigest()
    dest = PROJECTS / key
    # Publish both files together. Clones and undo keep their previous immutable revision.
    if not dest.is_dir():
        PROJECTS.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=PROJECTS) as tmp:
            stage = Path(tmp) / "revision"
            stage.mkdir()
            (stage / "layers.json.gz").write_bytes(gzip.compress(raw, compresslevel=3))
            (stage / "paint.png").write_bytes(mask)
            try:
                stage.rename(dest)
            except OSError:
                if not dest.is_dir():
                    raise
    return key


@ROUTES.post("/api/maskpro/projects")
async def save(request):
    payload = await request.json()
    prefix = "data:image/png;base64,"
    if not isinstance(payload, dict) or not isinstance(payload.get("paint"), str) or not payload["paint"].startswith(prefix):
        raise ValueError("Missing MaskPro mask PNG.")
    paint = read_png(base64.b64decode(payload["paint"][len(prefix):], validate=True))
    return web.json_response({"id": save_project(payload.get("project"), paint)})


@ROUTES.get("/api/maskpro/projects/{key}/paint")
async def paint_image(request):
    return web.FileResponse(project_dir(request.match_info["key"]) / "paint.png")


@ROUTES.get("/api/maskpro/projects/{key}/layers")
async def project_layers(request):
    path = project_dir(request.match_info["key"]) / "layers.json.gz"
    return web.Response(body=path.read_bytes(), content_type="application/json", headers={"Content-Encoding": "gzip"})


def user_brushes():
    if not BRUSHES.is_dir():
        return {}
    return {p.name: p for p in BRUSHES.iterdir()
            if p.suffix.lower() == ".png" and p.is_file() and not p.is_symlink()}


@ROUTES.get("/api/maskpro/brushes")
async def brushes(request):
    return web.json_response({"files": sorted(user_brushes())})


@ROUTES.get("/api/maskpro/brushes/{name}")
async def brush(request):
    path = user_brushes().get(request.match_info["name"])
    if path is None:
        raise ValueError("Unknown brush. Put your PNG in data/maskpro/brushes.")
    return web.FileResponse(path)


@ROUTES.post("/api/maskpro/cutout")
async def cutout(request):
    from nodes.birefnet.files import model_list
    from nodes.birefnet.runtime import remove_background
    model = request.query.get("model")
    if model not in {entry["path"] for entry in model_list()}:
        raise ValueError("Select an installed BiRefNet model.")
    image = read_png(await request.read())
    keep = remove_background(image, {"path": model})["mask"]
    return web.Response(body=png(ImageOps.invert(keep.convert("L"))), content_type="image/png")


def editor_inputs(images):
    if images.get("mask") is not None:
        images["mask"] = images["mask"].convert("L")
    return images


EDITOR_INPUTS = {"orion4d_maskpro": editor_inputs}


def process(params, image=None, mask=None, *, node_context=None):
    if node_context is not None:
        for port, value in editor_inputs({"image": image, "mask": mask}).items():
            if value is not None:
                node_context.inputs[port] = node_context.image(value, "input_" + port)
        node_context.save()

    key = params.get("project")
    if key:
        paint = read_png((project_dir(key) / "paint.png").read_bytes())
        keep = ImageOps.invert(paint.convert("L"))
    elif mask is not None:
        keep = mask.convert("L")
    else:
        keep = Image.new("L", image.size if image is not None else (512, 512), 255)
    if image is None:
        image = Image.new("RGB", keep.size)
    if keep.size != image.size:
        # Centre crop or pad, with unpainted margins. Never stretch a brush stroke.
        padded = Image.new("L", image.size, 255)
        padded.paste(keep, (int((image.width - keep.width) / 2), int((image.height - keep.height) / 2)))
        keep = padded
    if params.get("invert_mask"):
        keep = ImageOps.invert(keep)
    rgba = image.convert("RGBA")
    rgba.putalpha(keep)
    return {"mask": keep, "out": image, "image_rgba": rgba}


NODE = Node(
    "MaskPro", "\u270e", "Image", process, group="Background removal",
    ports=(("image", "Image"), ("mask", "Mask")), optional_ports=frozenset({"image", "mask"}),
    outputs=(("mask", "Mask"), ("out", "Image"), ("image_rgba", "Image RGBA")),
    preserve_mode=True, preview_provider=True, uses_node_context=True,
    fields={
        "project": {"kind": "text", "label": "MaskPro project", "hidden": True, "default": "", "maximumLength": 64},
        "invert_mask": {"kind": "boolean", "label": "Invert mask", "default": False},
        "auto_run": {"kind": "boolean", "label": "Run after save", "default": False},
        "preview_mode": {"kind": "select", "label": "Preview", "default": "image",
                         "options": [("image", "Image"), ("mask", "Mask"), ("rgba", "RGBA")]},
    },
    description="Paint and refine masks with pixel and path layers, selections and optional local BiRefNet cutout.",
)
