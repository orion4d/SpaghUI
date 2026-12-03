from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import shutil
import time
from typing import Any, Tuple
from urllib.parse import quote

import numpy as np
import torch
from PIL import Image

NODE_ID = "TextMakerPro"
DISPLAY_NAME = "TextMakerPro"
CATEGORY = "Orion4D_TextMakerPro"

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
CREATIONS_DIR = os.path.join(ROOT_DIR, "text_creations")
FX_DIR = os.path.join(ROOT_DIR, "web", "fx")
FONTS_DIR = os.path.join(ROOT_DIR, "fonts")
RENDERED_DIR = os.path.join(ROOT_DIR, "rendered_images")
os.makedirs(CREATIONS_DIR, exist_ok=True)
os.makedirs(FX_DIR, exist_ok=True)
os.makedirs(FONTS_DIR, exist_ok=True)
os.makedirs(RENDERED_DIR, exist_ok=True)

_DATA_URL_RE = re.compile(r"^data:image/(?:png|webp|jpeg|jpg);base64,", re.IGNORECASE)
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._ -]+")
_SAFE_FX_ID_RE = re.compile(r"[^A-Za-z0-9_]+")
_SAFE_FONT_RE = re.compile(r"[^A-Za-z0-9._ -]+")


def _safe_name(name: Any) -> str:
    raw = str(name or "").strip()
    if not raw:
        raw = time.strftime("TextMakerPro_%Y%m%d_%H%M%S")
    raw = os.path.basename(raw).replace("\\", "_").replace("/", "_")
    raw = _SAFE_NAME_RE.sub("_", raw).strip(" ._")
    return raw[:96] or time.strftime("TextMakerPro_%Y%m%d_%H%M%S")


def _safe_fx_filename(name: Any) -> str:
    raw = str(name or "").strip() or time.strftime("fx-manual-%Y%m%d-%H%M%S.js")
    raw = os.path.basename(raw).replace("\\", "_").replace("/", "_")
    raw = _SAFE_NAME_RE.sub("_", raw).strip(" ._")
    if not raw.lower().endswith(".js"):
        raw += ".js"
    if not raw.lower().startswith(("fx-", "fx_")):
        raw = f"fx-{raw}"
    return raw[:96] or time.strftime("fx-manual-%Y%m%d-%H%M%S.js")


def _fx_path_from_payload(payload: dict[str, Any]) -> tuple[str, str] | tuple[None, None]:
    filename = payload.get("filename") or payload.get("name") or ""
    fx_id = str(payload.get("id") or "").strip()
    if fx_id and not filename:
        for item in _list_fx_modules():
            if item.get("id") == fx_id:
                filename = item.get("filename") or ""
                break
    safe = _safe_fx_filename(filename)
    if not safe:
        return None, None
    full_path = os.path.abspath(os.path.join(FX_DIR, safe))
    if not full_path.startswith(os.path.abspath(FX_DIR) + os.sep):
        return None, None
    return safe, full_path


def _creation_paths(name: Any) -> tuple[str, str, str]:
    safe = _safe_name(name)
    return safe, os.path.join(CREATIONS_DIR, f"{safe}.json"), os.path.join(CREATIONS_DIR, f"{safe}.png")


def _blank_rgba(width: int, height: int, transparent: bool, background_hex: str) -> Image.Image:
    width = int(np.clip(int(width), 16, 8192))
    height = int(np.clip(int(height), 16, 8192))
    if transparent:
        return Image.new("RGBA", (width, height), (0, 0, 0, 0))
    return Image.new("RGBA", (width, height), _parse_hex(background_hex))


def _parse_hex(value: Any) -> tuple[int, int, int, int]:
    if not isinstance(value, str):
        return 255, 255, 255, 255

    raw = value.strip()
    if raw.lower() in {"transparent", "none", "alpha", "rgba"}:
        return 0, 0, 0, 0

    hx = raw.lstrip("#")
    if len(hx) == 3:
        hx = "".join(ch * 2 for ch in hx) + "FF"
    elif len(hx) == 4:
        hx = "".join(ch * 2 for ch in hx)
    elif len(hx) == 6:
        hx += "FF"

    if len(hx) != 8:
        return 255, 255, 255, 255

    try:
        return tuple(int(hx[i : i + 2], 16) for i in (0, 2, 4, 6))  # type: ignore[return-value]
    except ValueError:
        return 255, 255, 255, 255


def _decode_data_url(data_url: str) -> Image.Image | None:
    if not isinstance(data_url, str) or not data_url.strip():
        return None

    cleaned = data_url.strip()
    cleaned = _DATA_URL_RE.sub("", cleaned)

    try:
        raw = base64.b64decode(cleaned, validate=False)
        return Image.open(io.BytesIO(raw)).convert("RGBA")
    except Exception:
        return None


def _relative_image_ref(path: str) -> str:
    root = os.path.abspath(ROOT_DIR)
    full = os.path.abspath(path)
    return os.path.relpath(full, root).replace(os.sep, "/")


def _image_path_from_ref(ref: Any) -> str | None:
    raw = str(ref or "").strip()
    if not raw or raw.startswith("data:image/"):
        return None

    # The widget stores a lightweight project-relative path, for example:
    # rendered_images/TextMakerPro_20260101_120000_abcd1234.png
    raw = raw.split("?", 1)[0].replace("\\", "/").lstrip("/")
    raw = os.path.normpath(raw)
    if raw.startswith("..") or os.path.isabs(raw):
        return None

    allowed_roots = ("rendered_images", "text_creations")
    first = raw.split(os.sep, 1)[0]
    if first not in allowed_roots:
        return None

    full_path = os.path.abspath(os.path.join(ROOT_DIR, raw))
    root_abs = os.path.abspath(ROOT_DIR)
    if not full_path.startswith(root_abs + os.sep):
        return None
    if not full_path.lower().endswith(".png"):
        return None
    return full_path


def _load_image_reference(value: Any) -> Image.Image | None:
    raw = str(value or "").strip()
    if raw.startswith("data:image/"):
        return _decode_data_url(raw)
    path = _image_path_from_ref(raw)
    if not path or not os.path.exists(path):
        return None
    try:
        return Image.open(path).convert("RGBA")
    except Exception:
        return None


def _image_url(ref: str) -> str:
    return f"/textmakerpro/image?path={quote(ref)}"


def _save_rendered_image(image_data_url: str) -> tuple[str, str]:
    pil = _decode_data_url(image_data_url)
    if pil is None:
        raise ValueError("invalid_image_data")
    os.makedirs(RENDERED_DIR, exist_ok=True)
    digest = hashlib.sha1(image_data_url[-8192:].encode("utf-8", errors="ignore")).hexdigest()[:10]
    filename = f"TextMakerPro_{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns() % 1000000:06d}_{digest}.png"
    full_path = os.path.join(RENDERED_DIR, filename)
    pil.save(full_path)
    ref = _relative_image_ref(full_path)
    return ref, _image_url(ref)


def _copy_image_reference_to_png(source_ref: Any, destination_png: str) -> bool:
    # Supports both legacy Base64 workflows and the new lightweight path workflow.
    raw = str(source_ref or "").strip()
    if raw.startswith("data:image/"):
        pil = _decode_data_url(raw)
        if pil is None:
            return False
        pil.save(destination_png)
        return True

    source_path = _image_path_from_ref(raw)
    if source_path and os.path.exists(source_path):
        if os.path.abspath(source_path) == os.path.abspath(destination_png):
            return True
        shutil.copyfile(source_path, destination_png)
        return True

    pil = _load_image_reference(raw)
    if pil is not None:
        pil.save(destination_png)
        return True
    return False


def _image_to_data_url(path: str) -> str:
    if not os.path.exists(path):
        return ""
    try:
        with open(path, "rb") as handle:
            raw = base64.b64encode(handle.read()).decode("ascii")
        return f"data:image/png;base64,{raw}"
    except Exception:
        return ""


def _rgba_to_outputs(pil_rgba: Image.Image, transparent_background: bool, background_hex: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rgba = pil_rgba.convert("RGBA")
    if not transparent_background:
        rgba = Image.alpha_composite(Image.new("RGBA", rgba.size, _parse_hex(background_hex)), rgba)
    rgba_arr = np.asarray(rgba, dtype=np.float32) / 255.0

    rgba_tensor = torch.from_numpy(rgba_arr)[None, ...]
    alpha_tensor = torch.from_numpy(rgba_arr[:, :, 3].copy())[None, ...]

    rgb_arr = rgba_arr[:, :, :3]

    image_tensor = torch.from_numpy(np.ascontiguousarray(rgb_arr))[None, ...]
    return image_tensor, rgba_tensor, alpha_tensor


def _list_creations() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    os.makedirs(CREATIONS_DIR, exist_ok=True)
    for filename in sorted(os.listdir(CREATIONS_DIR), key=lambda f: os.path.getmtime(os.path.join(CREATIONS_DIR, f)), reverse=True):
        if not filename.lower().endswith(".json"):
            continue
        name = filename[:-5]
        json_path = os.path.join(CREATIONS_DIR, filename)
        png_path = os.path.join(CREATIONS_DIR, f"{name}.png")
        meta: dict[str, Any] = {"name": name, "has_png": os.path.exists(png_path), "mtime": os.path.getmtime(json_path)}
        try:
            with open(json_path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
            canvas = payload.get("config", payload).get("canvas", {}) if isinstance(payload, dict) else {}
            meta["width"] = int(canvas.get("width", 0) or 0)
            meta["height"] = int(canvas.get("height", 0) or 0)
        except Exception:
            pass
        items.append(meta)
    return items


def _js_string_meta(source: str, field: str) -> str | None:
    pattern = re.compile(rf"\b{re.escape(field)}\s*:\s*(['\"])(.*?)\1", re.DOTALL)
    match = pattern.search(source)
    if not match:
        return None
    return str(match.group(2)).strip()


def _slug_fx_id(filename: str) -> str:
    base = os.path.splitext(os.path.basename(filename))[0].strip() or "fx"
    slug = _SAFE_FX_ID_RE.sub("_", base.replace("-", "_")).strip("_")
    return slug or "fx"


def _friendly_fx_name(filename: str) -> str:
    base = os.path.splitext(os.path.basename(filename))[0]
    for prefix in ("fx-", "fx_", "textmakerpro-"):
        if base.lower().startswith(prefix):
            base = base[len(prefix):]
            break
    return base.replace("_", " ").replace("-", " ").strip().title() or filename


def _list_fx_modules() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    os.makedirs(FX_DIR, exist_ok=True)
    filenames = sorted(
        (name for name in os.listdir(FX_DIR) if name.lower().endswith(".js") and not name.startswith(".")),
        key=lambda name: name.lower(),
    )
    for filename in filenames:
        full_path = os.path.join(FX_DIR, filename)
        if not os.path.isfile(full_path):
            continue
        mtime = os.path.getmtime(full_path)
        fx_id = _slug_fx_id(filename)
        name = _friendly_fx_name(filename)
        description = ""
        try:
            with open(full_path, "r", encoding="utf-8") as handle:
                source = handle.read(65536)
            fx_id = _js_string_meta(source, "id") or fx_id
            name = _js_string_meta(source, "name") or name
            description = _js_string_meta(source, "description") or ""
        except Exception:
            pass
        items.append({
            "id": fx_id,
            "name": name,
            "description": description,
            "filename": filename,
            "path": f"./fx/{quote(filename)}?v={int(mtime)}",
            "mtime": mtime,
            "builtin": filename == "fx-circle-text.js",
        })
    return items


_FONT_EXTS = {".ttf", ".otf", ".woff", ".woff2"}


def _safe_font_filename(name: Any) -> str:
    raw = os.path.basename(str(name or "").replace("\\", "_").replace("/", "_"))
    raw = _SAFE_FONT_RE.sub("_", raw).strip(" ._")
    return raw


def _font_family_from_filename(filename: str) -> str:
    base = os.path.splitext(os.path.basename(filename))[0]
    return base.replace("_", " ").replace("-", " ").strip() or base


def _list_fonts() -> list[dict[str, Any]]:
    os.makedirs(FONTS_DIR, exist_ok=True)
    items: list[dict[str, Any]] = []
    for filename in sorted(os.listdir(FONTS_DIR), key=lambda n: n.lower()):
        full_path = os.path.join(FONTS_DIR, filename)
        ext = os.path.splitext(filename)[1].lower()
        if not os.path.isfile(full_path) or ext not in _FONT_EXTS:
            continue
        mtime = os.path.getmtime(full_path)
        family = _font_family_from_filename(filename)
        items.append({
            "family": family,
            "filename": filename,
            "path": f"/textmakerpro/font?name={quote(filename)}&v={int(mtime)}",
            "mtime": mtime,
        })
    return items


class TextMakerPro:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "canvas_width": ("INT", {"default": 1024, "min": 16, "max": 8192, "step": 1}),
                "canvas_height": ("INT", {"default": 1024, "min": 16, "max": 8192, "step": 1}),
                "transparent_background": ("BOOLEAN", {"default": True}),
                "background_hex": ("STRING", {"default": "#FFFFFF", "multiline": False}),
                "textmaker_file": ("STRING", {"default": "", "multiline": False}),
                "textmaker_config": ("STRING", {"default": "{}", "multiline": True}),
                "textmaker_image": ("STRING", {"default": "", "multiline": True}),
            }
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "MASK")
    RETURN_NAMES = ("image", "rgba", "alpha")
    FUNCTION = "make_text"
    CATEGORY = CATEGORY

    @classmethod
    def IS_CHANGED(cls, canvas_width, canvas_height, transparent_background, background_hex, textmaker_file="", textmaker_config="{}", textmaker_image=""):
        return (canvas_width, canvas_height, transparent_background, background_hex, textmaker_file, textmaker_config, textmaker_image)

    def make_text(
        self,
        canvas_width: int,
        canvas_height: int,
        transparent_background: bool = True,
        background_hex: str = "#FFFFFF",
        textmaker_file: str = "",
        textmaker_config: str = "{}",
        textmaker_image: str = "",
    ):
        pil = _load_image_reference(textmaker_image)
        size = (int(canvas_width), int(canvas_height))
        if pil is None:
            pil = _blank_rgba(*size, True, background_hex)
        elif pil.size != size:
            pil = pil.resize(size, Image.Resampling.LANCZOS)

        image, rgba, alpha = _rgba_to_outputs(pil, bool(transparent_background), background_hex)
        return (image, rgba, alpha)


# Optional HTTP API used by web/textmakerpro.js for local json+png presets.
try:
    from node_extensions import web  # type: ignore
    from .api import ROUTES  # type: ignore

    @ROUTES.get("/textmakerpro/list")
    async def textmakerpro_list(request):  # type: ignore[no-untyped-def]
        return web.json_response({"items": _list_creations()})

    @ROUTES.get("/textmakerpro/fx-list")
    async def textmakerpro_fx_list(request):  # type: ignore[no-untyped-def]
        return web.json_response({"items": _list_fx_modules()})

    @ROUTES.post("/textmakerpro/fx-save")
    async def textmakerpro_fx_save(request):  # type: ignore[no-untyped-def]
        try:
            payload = await request.json()
        except Exception:
            return web.json_response({"error": "invalid_json"}, status=400)
        source = str(payload.get("source") or "")
        if not source.strip():
            return web.json_response({"error": "empty_script"}, status=400)
        if len(source.encode("utf-8", errors="ignore")) > 1024 * 1024:
            return web.json_response({"error": "script_too_large"}, status=400)
        if "export" not in source or "apply" not in source:
            return web.json_response({"error": "script_must_export_apply"}, status=400)
        filename, full_path = _fx_path_from_payload(payload)
        if not filename or not full_path:
            return web.json_response({"error": "invalid_filename"}, status=400)
        suggested_id = _slug_fx_id(filename)
        if re.search(r"\bid\s*:\s*(['\"])manual_fx\1", source):
            source = re.sub(r"\bid\s*:\s*(['\"])manual_fx\1", f'id: "{suggested_id}"', source, count=1)
        if "export const info" not in source and "export let info" not in source and "export var info" not in source:
            source = f'export const info = {{ id: "{suggested_id}", name: "{_friendly_fx_name(filename)}", description: "Saved manual TextMakerPro FX." }};\n\n' + source
        try:
            os.makedirs(FX_DIR, exist_ok=True)
            with open(full_path, "w", encoding="utf-8") as handle:
                handle.write(source)
        except Exception as exc:
            return web.json_response({"error": f"save_failed: {exc}"}, status=500)
        item = next((item for item in _list_fx_modules() if item.get("filename") == filename), None)
        return web.json_response({"ok": True, "filename": filename, "id": item.get("id") if item else _slug_fx_id(filename), "items": _list_fx_modules()})

    @ROUTES.post("/textmakerpro/fx-delete")
    async def textmakerpro_fx_delete(request):  # type: ignore[no-untyped-def]
        try:
            payload = await request.json()
        except Exception:
            payload = {}
        filename, full_path = _fx_path_from_payload(payload)
        if not filename or not full_path:
            return web.json_response({"error": "invalid_filename"}, status=400)
        if filename == "fx-circle-text.js":
            return web.json_response({"error": "builtin_fx_cannot_be_deleted"}, status=400)
        if not os.path.exists(full_path):
            return web.json_response({"error": "not_found", "filename": filename}, status=404)
        try:
            os.remove(full_path)
        except Exception as exc:
            return web.json_response({"error": f"delete_failed: {exc}"}, status=500)
        return web.json_response({"ok": True, "filename": filename, "items": _list_fx_modules()})

    @ROUTES.get("/textmakerpro/font-list")
    async def textmakerpro_font_list(request):  # type: ignore[no-untyped-def]
        return web.json_response({"items": _list_fonts()})

    @ROUTES.get("/textmakerpro/font")
    async def textmakerpro_font(request):  # type: ignore[no-untyped-def]
        filename = _safe_font_filename(request.query.get("name", ""))
        if not filename:
            return web.Response(status=404, text="missing font")
        full_path = os.path.join(FONTS_DIR, filename)
        ext = os.path.splitext(filename)[1].lower()
        if ext not in _FONT_EXTS or not os.path.isfile(full_path):
            return web.Response(status=404, text="font not found")
        return web.FileResponse(full_path)

    @ROUTES.get("/textmakerpro/image")
    async def textmakerpro_image(request):  # type: ignore[no-untyped-def]
        path = _image_path_from_ref(request.query.get("path", ""))
        if not path or not os.path.isfile(path):
            return web.Response(status=404, text="image not found")
        return web.FileResponse(path)

    @ROUTES.post("/textmakerpro/render-image")
    async def textmakerpro_render_image(request):  # type: ignore[no-untyped-def]
        try:
            payload = await request.json()
        except Exception:
            return web.json_response({"error": "invalid_json"}, status=400)
        image_data_url = str(payload.get("imageDataUrl") or "")
        try:
            image_ref, image_url = _save_rendered_image(image_data_url)
        except Exception as exc:
            return web.json_response({"error": f"save_render_failed: {exc}"}, status=400)
        return web.json_response({"ok": True, "imagePath": image_ref, "imageUrl": image_url})

    @ROUTES.get("/textmakerpro/load")
    async def textmakerpro_load(request):  # type: ignore[no-untyped-def]
        name = request.query.get("name", "")
        safe, json_path, png_path = _creation_paths(name)
        if not os.path.exists(json_path):
            return web.json_response({"error": "not_found", "name": safe}, status=404)
        try:
            with open(json_path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except Exception as exc:
            return web.json_response({"error": f"invalid_json: {exc}", "name": safe}, status=500)
        config = payload.get("config", payload) if isinstance(payload, dict) else {}
        image_ref = _relative_image_ref(png_path) if os.path.exists(png_path) else ""
        return web.json_response({"name": safe, "config": config, "imagePath": image_ref, "imageUrl": _image_url(image_ref) if image_ref else "", "imageDataUrl": ""})

    @ROUTES.post("/textmakerpro/save")
    async def textmakerpro_save(request):  # type: ignore[no-untyped-def]
        try:
            payload = await request.json()
        except Exception:
            return web.json_response({"error": "invalid_json"}, status=400)

        name = payload.get("name") or payload.get("file") or ""
        config = payload.get("config") if isinstance(payload.get("config"), dict) else {}
        image_ref = str(payload.get("imagePath") or payload.get("imageRef") or payload.get("imageDataUrl") or "")
        safe, json_path, png_path = _creation_paths(name)
        os.makedirs(CREATIONS_DIR, exist_ok=True)

        config = dict(config)
        canvas = dict(config.get("canvas") or {})
        try:
            if payload.get("canvasWidth") is not None:
                canvas["width"] = int(np.clip(int(payload.get("canvasWidth")), 16, 8192))
            if payload.get("canvasHeight") is not None:
                canvas["height"] = int(np.clip(int(payload.get("canvasHeight")), 16, 8192))
        except Exception:
            pass
        if payload.get("transparentBackground") is not None:
            canvas["transparent_background"] = bool(payload.get("transparentBackground"))
        if payload.get("backgroundHex") is not None:
            canvas["background_hex"] = str(payload.get("backgroundHex") or "#FFFFFF")
        if canvas:
            canvas.setdefault("width", 1024)
            canvas.setdefault("height", 1024)
            canvas.setdefault("transparent_background", True)
            canvas.setdefault("background_hex", "#FFFFFF")
            config["canvas"] = canvas
        config["version"] = int(config.get("version") or 9)

        saved_payload = {
            "name": safe,
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "config": config,
            "png": f"{safe}.png",
        }
        try:
            with open(json_path, "w", encoding="utf-8") as handle:
                json.dump(saved_payload, handle, ensure_ascii=False, indent=2)
        except Exception as exc:
            return web.json_response({"error": f"save_json_failed: {exc}"}, status=500)

        if image_ref:
            try:
                if not _copy_image_reference_to_png(image_ref, png_path):
                    return web.json_response({"error": "invalid_image_reference", "name": safe}, status=400)
                target_size = (int(canvas.get("width", 1024)), int(canvas.get("height", 1024)))
                if target_size[0] * target_size[1] > 40_000_000:
                    return web.json_response({"error": "Canvas exceeds 40 megapixels."}, status=400)
                with Image.open(png_path) as original:
                    artwork = original.convert("RGBA")
                if artwork.size != target_size:
                    artwork.resize(target_size, Image.Resampling.LANCZOS).save(png_path)
            except Exception as exc:
                return web.json_response({"error": f"save_png_failed: {exc}", "name": safe}, status=500)

        image_path = _relative_image_ref(png_path) if os.path.exists(png_path) else ""
        return web.json_response({"ok": True, "name": safe, "imagePath": image_path, "imageUrl": _image_url(image_path) if image_path else "", "items": _list_creations()})

    @ROUTES.post("/textmakerpro/delete")
    async def textmakerpro_delete(request):  # type: ignore[no-untyped-def]
        try:
            payload = await request.json()
        except Exception:
            payload = {}
        safe, json_path, png_path = _creation_paths(payload.get("name") or "")
        deleted = []
        for path in (json_path, png_path):
            if os.path.exists(path):
                try:
                    os.remove(path)
                    deleted.append(os.path.basename(path))
                except Exception as exc:
                    return web.json_response({"error": f"delete_failed: {exc}", "name": safe}, status=500)
        return web.json_response({"ok": True, "name": safe, "deleted": deleted, "items": _list_creations()})
except Exception as route_error:
    print(f"[TextMakerPro] HTTP preset API not available: {route_error}")


NODE_CLASS_MAPPINGS = {NODE_ID: TextMakerPro}
NODE_DISPLAY_NAME_MAPPINGS = {NODE_ID: DISPLAY_NAME}
