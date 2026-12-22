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


def is_sam31(file):
    """Check the Multiplex and interactive heads without loading the tensors."""
    from safetensors import SafetensorError, safe_open

    if file.suffix.lower() != ".safetensors" or not file.is_file():
        return False
    try:
        with safe_open(str(file), framework="np") as handle:
            keys = handle.keys()
            return ("tracker.model.output_valid_embed" in keys and
                    any(".interactive_convs." in key for key in keys))
    except (OSError, SafetensorError):
        return False


def saved_sam31():
    try:
        file = Path(json.loads((ROOT / "sam31.json").read_text(encoding="utf-8"))["path"])
        if file.is_absolute() and is_sam31(file):
            return file
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def remember_sam31(file):
    file = Path(file).resolve()
    if not is_sam31(file):
        raise ValueError("Choose a SAM 3.1 Multiplex .safetensors file.")
    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as folder:
        tmp = Path(folder) / "sam31.json"
        tmp.write_text(json.dumps({"path": str(file)}), encoding="utf-8")
        tmp.replace(ROOT / tmp.name)


def sam31_models():
    from model_paths import list_models, resolve_model
    from nodes.sam31 import WEIGHTS

    models = {}
    saved = saved_sam31()
    if saved:
        models[saved] = str(saved)
    # Try the catalogue path directly even when a nested junction is skipped
    # by the general model scanner. Keep relative paths for the standard library.
    for folder in ("diffusion_models", "sam3", "sam31", "sam", "sams", "segmentation"):
        paths = list_models(folder)
        if folder == "diffusion_models":
            paths = [WEIGHTS, *paths]
        for path in paths:
            if folder == "diffusion_models" and not re.search(r"sam[_ .-]*3[._-]?1|multiplex", path, re.I):
                continue
            try:
                file = resolve_model(folder, path)
            except (OSError, ValueError, RuntimeError):
                continue
            if file not in models and is_sam31(file):
                models[file] = path if folder == "diffusion_models" else str(file)
    return [{"path": key, "name": file.name, "location": str(file)} for file, key in models.items()]


@ROUTES.post("/api/maskpro/sam31/pick")
async def sam31_pick(request):
    from model_paths import preferred_directory
    from spaghui_app.server import pick_directory

    if await request.json() != {}:
        raise ValueError("Choose a model using the native picker.")
    saved = saved_sam31()
    initial = saved.parent if saved else preferred_directory("diffusion_models")
    if not saved and (initial / "segmentation").is_dir():
        initial /= "segmentation"
    selected = pick_directory(initial, "SAM 3.1 Multiplex", "checkpoint")
    if not selected:
        return web.json_response({})
    remember_sam31(selected)
    return web.json_response({"models": sam31_models()})


@ROUTES.get("/api/maskpro/sam31")
async def sam31_list(request):
    return web.json_response({"models": sam31_models()})


@ROUTES.post("/api/maskpro/sam31/interactive")
async def sam31_interactive(request):
    return await sam31_cutout(request, interactive=True)


@ROUTES.post("/api/maskpro/sam31")
async def sam31_cutout(request, *, interactive=False):
    from urllib.parse import unquote
    from nodes.sam31 import NODES
    from spaghui_app.server import RUN_LOCK

    # Keep the original PNG as the request body and the prompt out of the URL.
    settings = json.loads(unquote(request.headers.get("X-MaskPro-Settings", "{}")))
    node = NODES["sam31_interactive" if interactive else "sam31_image"]
    if not isinstance(settings, dict) or set(settings).difference(node.fields):
        raise ValueError("Invalid SAM 3.1 settings.")
    if interactive:
        if not isinstance(settings.get("selection"), str) or not settings["selection"]:
            raise ValueError("Add a positive point or a rectangle.")
    elif not isinstance(settings.get("prompt"), str) or not settings["prompt"].strip():
        raise ValueError("Enter a short English description.")
    if settings.get("path") not in [entry["path"] for entry in sam31_models()]:
        raise ValueError("Install SAM 3.1 Multiplex in Models → Segmentation.")
    image = read_png(await request.read())
    if not RUN_LOCK.acquire(blocking=False):
        return web.json_response({"error": "SpaghUI is busy. Try again after the current run."}, status=409)
    try:
        # Use the graph node's field validation, device selection and detection cache.
        inputs = [image if port == "image" else None for port, _ in node.ports]
        result = node.process(settings, *inputs, checkpoint=lambda: None)
    finally:
        RUN_LOCK.release()
    keep = result["out"].convert("L")
    if not result["count"] or not keep.getbbox():
        error = ("No match. Adjust the points or rectangles." if interactive else
                 "No match. Try a different prompt or lower the confidence.")
        return web.json_response({"error": error}, status=422)
    # MaskPro stores removed pixels as white. The graph's mask keeps white pixels.
    return web.Response(body=png(ImageOps.invert(keep)), content_type="image/png",
                        headers={"X-SAM-Count": str(result["count"])})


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
    description="Paint and refine masks with pixel and path layers, selections and local BiRefNet or SAM 3.1 cutout.",
)
