# --- START OF FILE image_to_prompt_ollama.py ---
# ImageToPrompt Ollama - Orion4D_MetaPrompt
# Dedicated vision node for image captioning / image-to-prompt.
# v18: simplified single-image input node. Multi-image merge was removed for speed and reliability.

from __future__ import annotations

import base64
import hashlib
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from io import BytesIO
from typing import Any

import numpy as np
from node_extensions import web
from PIL import Image
from .api import ROUTES

from .metaprompt import _COMFY_ROOT, _is_safe_path, _resolve_tokens, _tokenize_path

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_BATCH_FOLDER = "{PACKAGE}/vision_inputs"
_NODE_DIR = os.path.dirname(os.path.abspath(__file__))
_VISION_PRESETS_DIR = os.path.join(_NODE_DIR, "vision_presets")
_VISION_INPUTS_DIR = os.path.join(_NODE_DIR, "vision_inputs")
os.makedirs(_VISION_PRESETS_DIR, exist_ok=True)
os.makedirs(_VISION_INPUTS_DIR, exist_ok=True)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

DEFAULT_SYSTEM = "You are a precise visual captioner. You must describe only the attached image. Never invent scenery, characters, objects, lighting or style that are not visible. Return only one clean image prompt."
DEFAULT_INSTRUCTION = (
    "Describe the attached image accurately. First identify the main visible subject. "
    "Then add only visible details: background, pose, colors, lighting, framing, texture, style and camera view. "
    "Do not transform the image into a fantasy scene. Do not add ruins, jungle, underwater scenes, extra characters or cinematic elements unless they are clearly visible. "
    "Return one concise generative image prompt only."
)
DEFAULT_MERGE_INSTRUCTION = "Describe image_1 as the main subject, but use the visual style, color palette and atmosphere of image_2."


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------
def _clean_url(url: str | None) -> str:
    url = (url or DEFAULT_OLLAMA_URL).strip().rstrip("/")
    return url or DEFAULT_OLLAMA_URL


def _safe_json_error(message: str, status: int = 400):
    return web.json_response({"error": message}, status=status)


def _safe_preset_name(name: str) -> str:
    name = (name or "").strip()
    name = re.sub(r"[^a-zA-Z0-9_\- .]", "_", name)
    name = re.sub(r"\s+", " ", name).strip(" .")
    if not name:
        raise ValueError("Preset name is required")
    if len(name) > 80:
        name = name[:80].strip(" .")
    return name


def _preset_path(name: str) -> str:
    return os.path.join(_VISION_PRESETS_DIR, _safe_preset_name(name) + ".json")


def _parse_int(value: Any, default: int, min_value: int | None = None, max_value: int | None = None) -> int:
    try:
        out = int(float(str(value).strip()))
    except Exception:
        out = default
    if min_value is not None:
        out = max(min_value, out)
    if max_value is not None:
        out = min(max_value, out)
    return out


def _parse_float(value: Any, default: float) -> float:
    try:
        return float(str(value).strip().replace(",", "."))
    except Exception:
        return default


def _split_exts(raw: Any) -> list[str]:
    if isinstance(raw, list):
        items = raw
    else:
        items = re.split(r"[,;\s]+", str(raw or "png,jpg,jpeg,webp"))
    exts = []
    for item in items:
        ext = str(item or "").strip().lower().lstrip(".")
        if not ext:
            continue
        dot = "." + ext
        if dot in IMAGE_EXTS and ext not in exts:
            exts.append(ext)
    return exts or ["png", "jpg", "jpeg", "webp"]


def _sanitize_state(state: dict[str, Any] | None) -> dict[str, Any]:
    state = state or {}
    return {
        "version": 1,
        "customRoot": str(state.get("customRoot", "") or ""),
        "useBatchFolder": bool(state.get("useBatchFolder", False)),
        "batchFolderPath": str(state.get("batchFolderPath", DEFAULT_BATCH_FOLDER) or DEFAULT_BATCH_FOLDER),
        "batchRecursive": bool(state.get("batchRecursive", False)),
        "batchMaxImages": _parse_int(state.get("batchMaxImages", 50), 50, 1, 10000),
        "batchExtensions": _split_exts(state.get("batchExtensions", ["png", "jpg", "jpeg", "webp"])),
        "processingMode": "single",
    }


def _sanitize_settings(settings: dict[str, Any] | None) -> dict[str, Any]:
    settings = settings or {}
    return {
        "version": 1,
        "enabled": bool(settings.get("enabled", False)),
        "url": _clean_url(settings.get("url", DEFAULT_OLLAMA_URL)),
        "model": str(settings.get("model", "") or ""),
        "apiMode": str(settings.get("apiMode", "auto") or "auto"),
        "temperature": str(settings.get("temperature", "0.7") or "0.7"),
        "maxTokens": str(settings.get("maxTokens", "512") or "512"),
        "keepAlive": str(settings.get("keepAlive", "5m") or "5m"),
        "timeoutSec": str(settings.get("timeoutSec", "300") or "300"),
        "seedMode": str(settings.get("seedMode", "off") or "off"),
        "seedValue": str(settings.get("seedValue", "0") or "0"),
        "retryIfUnchanged": bool(settings.get("retryIfUnchanged", True)),
        "fallbackOnEmpty": bool(settings.get("fallbackOnEmpty", True)),
        "fallbackMode": str(settings.get("fallbackMode", "return_empty") or "return_empty"),
        "systemPrompt": str(settings.get("systemPrompt", DEFAULT_SYSTEM) or DEFAULT_SYSTEM),
        "instruction": str(settings.get("instruction", DEFAULT_INSTRUCTION) or DEFAULT_INSTRUCTION),
    }


def _settings_for_preset(settings: dict[str, Any]) -> dict[str, Any]:
    """Persist only Ollama/vision settings. Never save source images or batch folder path."""
    return _sanitize_settings(settings)


def _image_file_signature(path: str, custom_root: str = "") -> dict[str, Any] | None:
    try:
        resolved = _resolve_tokens(path, custom_root)
        if not _is_safe_path(resolved, custom_root) or not os.path.isfile(resolved):
            return None
        st = os.stat(resolved)
        return {"path": _tokenize_path(resolved, custom_root), "mtime_ns": st.st_mtime_ns, "size": st.st_size}
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Folder scanning / image encoding
# ---------------------------------------------------------------------------
def _scan_image_folder(folder: str, custom_root: str = "", recursive: bool = False, max_images: int = 50, extensions: list[str] | None = None) -> list[dict[str, Any]]:
    folder_resolved = _resolve_tokens(folder, custom_root)
    if not _is_safe_path(folder_resolved, custom_root):
        raise ValueError("Folder path is outside allowed roots")
    if not os.path.isdir(folder_resolved):
        raise ValueError("Folder not found")

    allowed = {"." + e.lower().lstrip(".") for e in (extensions or ["png", "jpg", "jpeg", "webp"])}
    allowed = allowed & IMAGE_EXTS
    if not allowed:
        allowed = {".png", ".jpg", ".jpeg", ".webp"}

    found: list[dict[str, Any]] = []
    if recursive:
        iterator = []
        for root, dirs, files in os.walk(folder_resolved):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            for name in sorted(files, key=str.lower):
                iterator.append(os.path.join(root, name))
    else:
        iterator = [os.path.join(folder_resolved, name) for name in sorted(os.listdir(folder_resolved), key=str.lower)]

    for path in iterator:
        if len(found) >= max_images:
            break
        if not os.path.isfile(path):
            continue
        if os.path.splitext(path)[1].lower() not in allowed:
            continue
        found.append({
            "name": os.path.basename(path),
            "path": path,
            "path_token": _tokenize_path(path, custom_root),
            "size": os.path.getsize(path),
            "mtime_ns": os.stat(path).st_mtime_ns,
        })
    return found


def _pil_to_base64(img: Image.Image) -> str:
    """Encode an image for Ollama vision.

    The regular SpaghUI Ollama nodes work through the official Python client.
    This node now sends a conservative RGB/JPEG payload first because several
    local vision models are less reliable with large PNG payloads through raw HTTP.
    """
    if img.mode == "RGBA":
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.getchannel("A"))
        img = bg
    elif img.mode != "RGB":
        img = img.convert("RGB")

    # Keep enough detail for captioning, avoid huge base64 payloads.
    max_side = 1280
    w, h = img.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)

    buf = BytesIO()
    img.save(buf, format="JPEG", quality=92, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _path_to_base64(path: str, custom_root: str = "") -> str:
    resolved = _resolve_tokens(path, custom_root)
    if not _is_safe_path(resolved, custom_root):
        raise ValueError("Image path is outside allowed roots")
    if not os.path.isfile(resolved):
        raise ValueError("Image file not found")
    with Image.open(resolved) as img:
        return _pil_to_base64(img)


def _image_tensor_to_pil(tensor: Any) -> list[Image.Image]:
    if tensor is None:
        return []
    arr = tensor.detach().cpu().numpy() if hasattr(tensor, "detach") else tensor.cpu().numpy() if hasattr(tensor, "cpu") else np.asarray(tensor)
    if arr.ndim == 3:
        arr = arr[None, ...]
    if arr.ndim != 4:
        return []
    out: list[Image.Image] = []
    for i in range(arr.shape[0]):
        a = arr[i]
        if a.dtype.kind == "f":
            a = a * 255.0
        a = np.clip(a, 0, 255).astype(np.uint8)
        if a.shape[-1] == 1:
            a = np.repeat(a, 3, axis=-1)
        if a.shape[-1] >= 4:
            a = a[:, :, :4]
        elif a.shape[-1] >= 3:
            a = a[:, :, :3]
        out.append(Image.fromarray(a))
    return out


def _collect_connected_images(image_1=None) -> list[dict[str, Any]]:
    """Collect the single connected IMAGE input.

    The node deliberately uses one visual input only. If a Comfy batch is
    connected, the first frame is used to keep runtime predictable.
    """
    pils = _image_tensor_to_pil(image_1)
    if not pils:
        return []
    return [{"source": "image_1", "b64": _pil_to_base64(pils[0]), "batch_frames": len(pils)}]


# ---------------------------------------------------------------------------
# Ollama helpers
# ---------------------------------------------------------------------------
def _ollama_options(settings: dict[str, Any], *, force_seed_off: bool = False) -> tuple[dict[str, Any], int | None]:
    options: dict[str, Any] = {}
    options["temperature"] = _parse_float(settings.get("temperature", "0.7"), 0.7)
    options["num_predict"] = _parse_int(settings.get("maxTokens", "512"), 512, -2, 131072)

    seed_used: int | None = None
    seed_mode = str(settings.get("seedMode", "off") or "off").strip().lower()
    if not force_seed_off and seed_mode in {"fixed", "randomize"}:
        if seed_mode == "randomize":
            seed_used = random.randint(0, 2 ** 31 - 1)
        else:
            seed_used = _parse_int(settings.get("seedValue", "0"), 0, 0, 2 ** 31 - 1)
        options["seed"] = seed_used
    return options, seed_used


def _parse_ollama_response(raw: str, mode: str) -> str:
    parsed = json.loads(raw) if raw else {}
    if mode == "chat":
        msg = parsed.get("message") or {}
        if isinstance(msg, dict):
            return str(msg.get("content", "") or "").strip()
        return ""
    return str(parsed.get("response", "") or "").strip()


def _candidate_modes(settings: dict[str, Any]) -> list[str]:
    mode = str(settings.get("apiMode", "auto") or "auto").strip().lower()
    if mode == "chat":
        return ["chat"]
    if mode == "generate":
        return ["generate"]
    if mode in {"auto_chat_generate", "chat_generate"}:
        return ["chat", "generate"]
    # Vision models in Ollama are generally more reliable through /api/generate.
    # Some models answer through /api/chat while ignoring the image payload, which
    # produces plausible but unrelated hallucinated prompts. For this dedicated
    # image-to-prompt node, the default auto mode must therefore try generate first.
    return ["generate", "chat"]


def _build_merge_instruction(state: dict[str, Any], image_count: int) -> str:
    custom = str(state.get("mergeInstruction", "") or "").strip()
    if custom:
        return custom
    mode = str(state.get("mergeMode", "img1_subject_img2_style") or "img1_subject_img2_style")
    if mode == "img1_subject_img2_environment":
        return "Use image_1 for the main subject and composition, and use image_2 for environment, setting, color mood and atmosphere."
    if mode == "img1_composition_img2_style":
        return "Use image_1 for composition and subject placement, and use image_2 for visual style, rendering technique, palette and mood."
    if mode == "img1_subject_img2_style_img3_lighting" and image_count >= 3:
        return "Use image_1 for the main subject, image_2 for visual style and color palette, and image_3 for lighting, atmosphere and mood."
    return DEFAULT_MERGE_INSTRUCTION


def _build_user_prompt(settings: dict[str, Any], state: dict[str, Any], *, mode: str, image_count: int, retry: bool = False) -> str:
    instruction = str(settings.get("instruction", DEFAULT_INSTRUCTION) or DEFAULT_INSTRUCTION).strip()
    retry_line = ""
    if retry:
        retry_line = "\nIMPORTANT: The previous answer was empty or unusable. Return one precise image-generation prompt only."
    if mode == "merge":
        merge_instruction = _build_merge_instruction(state, image_count)
        return (
            f"{instruction}\n\n"
            f"There are {image_count} reference images, named image_1, image_2 and image_3 in order when present.\n"
            f"MERGE TASK: {merge_instruction}\n"
            "Return one single coherent generative image prompt, no explanation."
            f"{retry_line}"
        )
    if mode == "separate":
        return f"{instruction}\nReturn only one clean prompt for this image, no explanation.{retry_line}"
    return f"{instruction}{retry_line}"


def _build_text_merge_prompt(state: dict[str, Any], captions: list[dict[str, Any]]) -> str:
    """Build the text-only prompt used after individual vision captioning.

    This is intentionally separated from visual encoding: local vision models are
    usually much more reliable when they describe one image at a time. The final
    merge is then handled as a pure text prompt-engineering task.
    """
    merge_instruction = _build_merge_instruction(state, len(captions))
    parts = []
    for item in captions:
        idx = item.get("index", "?")
        source = item.get("source", f"image_{idx}")
        caption = str(item.get("caption", "") or "").strip()
        parts.append(f"--- Description of image_{idx} ({source}) ---\n{caption}")
    joined = "\n\n".join(parts)
    return (
        "You are an expert prompt engineer for generative image models.\n"
        f"TASK: {merge_instruction}\n\n"
        f"{joined}\n\n"
        "Create ONE coherent final image-generation prompt from the descriptions above. "
        "Respect the requested image roles. Do not add explanations, markdown, labels, bullets, or analysis. "
        "Return only the final prompt."
    )



def _extract_client_text(response: Any, mode: str) -> str:
    """Handle several ollama-python response shapes."""
    if response is None:
        return ""
    if isinstance(response, dict):
        if mode == "chat":
            msg = response.get("message") or {}
            if isinstance(msg, dict):
                return str(msg.get("content", "") or "").strip()
            content = getattr(msg, "content", "")
            return str(content or "").strip()
        return str(response.get("response", "") or "").strip()
    if mode == "chat":
        msg = getattr(response, "message", None)
        if isinstance(msg, dict):
            return str(msg.get("content", "") or "").strip()
        return str(getattr(msg, "content", "") or "").strip()
    return str(getattr(response, "response", "") or "").strip()


def _ollama_request_client(settings: dict[str, Any], user_prompt: str, images_b64: list[str], *, mode: str, force_seed_off: bool = False, system_override: str | None = None) -> tuple[str, int | None]:
    """Use ollama-python first, matching the behavior of common SpaghUI Ollama nodes."""
    try:
        from ollama import Client  # type: ignore
    except Exception as e:
        raise RuntimeError(f"ollama Python package unavailable: {e}") from e

    model = str(settings.get("model", "") or "").strip()
    if not model:
        raise RuntimeError("ImageToPrompt Ollama is enabled but no Ollama model is selected.")

    options, seed_used = _ollama_options(settings, force_seed_off=force_seed_off)
    system = str(system_override if system_override is not None else settings.get("systemPrompt", DEFAULT_SYSTEM) or DEFAULT_SYSTEM).strip()
    keep_alive = str(settings.get("keepAlive", "5m") or "5m")
    client = Client(host=_clean_url(settings.get("url")))

    if mode == "chat":
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        user_msg = {"role": "user", "content": user_prompt}
        if images_b64:
            user_msg["images"] = images_b64
        messages.append(user_msg)
        try:
            response = client.chat(model=model, messages=messages, options=options or None, keep_alive=keep_alive)
        except TypeError:
            response = client.chat(model=model, messages=messages, options=options or None)
    else:
        kwargs = dict(model=model, system=system, prompt=user_prompt, options=options or None, keep_alive=keep_alive)
        if images_b64:
            kwargs["images"] = images_b64
        try:
            response = client.generate(**kwargs)
        except TypeError:
            kwargs.pop("keep_alive", None)
            response = client.generate(**kwargs)

    return _extract_client_text(response, mode), seed_used

def _ollama_request(settings: dict[str, Any], user_prompt: str, images_b64: list[str], *, mode: str, timeout_seconds: int, retry: bool = False, force_seed_off: bool = False, system_override: str | None = None) -> tuple[str, int | None]:
    model = str(settings.get("model", "") or "").strip()
    if not model:
        raise RuntimeError("ImageToPrompt Ollama is enabled but no Ollama model is selected.")

    options, seed_used = _ollama_options(settings, force_seed_off=force_seed_off)
    system = str(system_override if system_override is not None else settings.get("systemPrompt", DEFAULT_SYSTEM) or DEFAULT_SYSTEM).strip()
    keep_alive = str(settings.get("keepAlive", "5m") or "5m")

    if mode == "chat":
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        user_msg = {"role": "user", "content": user_prompt}
        if images_b64:
            user_msg["images"] = images_b64
        messages.append(user_msg)
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "keep_alive": keep_alive,
        }
        endpoint = "/api/chat"
    else:
        payload = {
            "model": model,
            "system": system,
            "prompt": user_prompt,
            "stream": False,
            "keep_alive": keep_alive,
        }
        if images_b64:
            payload["images"] = images_b64
        endpoint = "/api/generate"

    if options:
        payload["options"] = options

    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        _clean_url(settings.get("url")) + endpoint,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return _parse_ollama_response(raw, mode), seed_used
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(body)
            msg = parsed.get("error") or parsed.get("message") or body
        except Exception:
            msg = body or str(e)
        raise RuntimeError(f"Ollama {endpoint} HTTP {e.code}: {msg}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"Ollama connection error: {e.reason}") from e


def _try_ollama_candidates(settings: dict[str, Any], state: dict[str, Any], images_b64: list[str], *, processing_mode: str, timeout_seconds: int, retry: bool, user_prompt_override: str | None = None, system_override: str | None = None) -> tuple[str, dict[str, Any]]:
    errors: list[str] = []
    seed_mode = str(settings.get("seedMode", "off") or "off").lower()
    force_seed_variants = [False, True] if seed_mode in {"fixed", "randomize"} else [False]
    seed_used: int | None = None

    user_prompt = user_prompt_override or _build_user_prompt(settings, state, mode=processing_mode, image_count=len(images_b64), retry=retry)
    for force_seed_off in force_seed_variants:
        for mode in _candidate_modes(settings):
            label = mode + (" without seed" if force_seed_off else "")
            # First try the official ollama Python client. This matches the behavior
            # of widely used SpaghUI Ollama nodes and is more reliable for vision models
            # than hand-built raw HTTP payloads on some local installs.
            try:
                out, seed = _ollama_request_client(
                    settings,
                    user_prompt,
                    images_b64,
                    mode=mode,
                    force_seed_off=force_seed_off,
                    system_override=system_override,
                )
                if seed is not None:
                    seed_used = seed
                if out:
                    return out, {"api_mode_used": label, "transport_used": "ollama-python", "seed_used": seed_used, "error": ""}
                errors.append(f"{label} via ollama-python: empty response")
            except Exception as e:
                errors.append(f"{label} via ollama-python: {e}")

            # Fallback to raw HTTP for environments without ollama-python.
            try:
                out, seed = _ollama_request(
                    settings,
                    user_prompt,
                    images_b64,
                    mode=mode,
                    timeout_seconds=timeout_seconds,
                    retry=retry,
                    force_seed_off=force_seed_off,
                    system_override=system_override,
                )
                if seed is not None:
                    seed_used = seed
                if out:
                    return out, {"api_mode_used": label, "transport_used": "raw-http", "seed_used": seed_used, "error": ""}
                errors.append(f"{label} via raw-http: empty response")
            except Exception as e:
                errors.append(f"{label} via raw-http: {e}")
    return "", {"api_mode_used": "", "seed_used": seed_used, "error": "; ".join(errors)}


def _fallback_prompt(settings: dict[str, Any]) -> str:
    mode = str(settings.get("fallbackMode", "return_empty") or "return_empty")
    if mode == "generic_caption":
        return "A detailed visual image prompt could not be generated from the provided image."
    if mode == "source_placeholder":
        return "[Image prompt unavailable]"
    return ""


def _vision_generate(settings: dict[str, Any], state: dict[str, Any], images_b64: list[str], *, processing_mode: str) -> tuple[str, dict[str, Any]]:
    timeout_seconds = _parse_int(settings.get("timeoutSec", "300"), 300, 1, 3600)
    debug: dict[str, Any] = {"attempts": [], "fallback_used": False, "empty_response": False}

    first, info = _try_ollama_candidates(settings, state, images_b64, processing_mode=processing_mode, timeout_seconds=timeout_seconds, retry=False)
    debug["attempts"].append(info)
    if first:
        debug.update(info)
        return first, debug

    if bool(settings.get("retryIfUnchanged", True)):
        second, info2 = _try_ollama_candidates(settings, state, images_b64, processing_mode=processing_mode, timeout_seconds=timeout_seconds, retry=True)
        debug["attempts"].append(info2)
        if second:
            debug.update(info2)
            debug["retry_used"] = True
            return second, debug

    debug["empty_response"] = True
    debug["error"] = info.get("error", "Ollama returned an empty response")
    if bool(settings.get("fallbackOnEmpty", True)):
        debug["fallback_used"] = True
        return _fallback_prompt(settings), debug
    raise RuntimeError("Ollama returned an empty response. " + str(debug.get("error", "")))




def _text_merge_generate(settings: dict[str, Any], state: dict[str, Any], merge_prompt: str) -> tuple[str, dict[str, Any]]:
    """Run the final multi-image merge as a text-only Ollama task."""
    timeout_seconds = _parse_int(settings.get("timeoutSec", "300"), 300, 1, 3600)
    system = (
        "You are an expert prompt engineer for generative image models. "
        "You merge visual descriptions into one coherent prompt. Return only the final prompt."
    )
    debug: dict[str, Any] = {"attempts": [], "fallback_used": False, "empty_response": False, "text_only_merge": True}

    first, info = _try_ollama_candidates(
        settings,
        state,
        [],
        processing_mode="text_merge",
        timeout_seconds=timeout_seconds,
        retry=False,
        user_prompt_override=merge_prompt,
        system_override=system,
    )
    debug["attempts"].append(info)
    if first:
        debug.update(info)
        return first, debug

    if bool(settings.get("retryIfUnchanged", True)):
        retry_prompt = merge_prompt + "\n\nIMPORTANT: Return a single concise final prompt now. Do not answer with an empty message."
        second, info2 = _try_ollama_candidates(
            settings,
            state,
            [],
            processing_mode="text_merge",
            timeout_seconds=timeout_seconds,
            retry=True,
            user_prompt_override=retry_prompt,
            system_override=system,
        )
        debug["attempts"].append(info2)
        if second:
            debug.update(info2)
            debug["retry_used"] = True
            return second, debug

    debug["empty_response"] = True
    debug["error"] = debug["attempts"][-1].get("error", "Ollama returned an empty text merge response") if debug["attempts"] else "Ollama returned an empty text merge response"
    if bool(settings.get("fallbackOnEmpty", True)):
        debug["fallback_used"] = True
        return _fallback_prompt(settings), debug
    raise RuntimeError("Ollama returned an empty text merge response. " + str(debug.get("error", "")))


# ---------------------------------------------------------------------------
# API routes
# ---------------------------------------------------------------------------
@ROUTES.get("/orion4d/metaprompt/vision_comfy_root")
async def vision_comfy_root(request):
    return web.json_response({
        "root": _COMFY_ROOT,
        "tokens": ["{COMFY}", "{CUSTOM}"],
        "token_values": {"{COMFY}": _COMFY_ROOT},
        "vision_inputs": _tokenize_path(_VISION_INPUTS_DIR),
        "vision_presets": _VISION_PRESETS_DIR,
    })


@ROUTES.get("/orion4d/metaprompt/vision_models")
async def vision_models(request):
    url = _clean_url(request.rel_url.query.get("url", DEFAULT_OLLAMA_URL))
    req = urllib.request.Request(url + "/api/tags", method="GET")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        data = json.loads(raw)
        models = data.get("models", [])
        names = []
        for m in models:
            if isinstance(m, dict):
                names.append(m.get("model") or m.get("name") or "")
        names = [n for n in names if n]
        return web.json_response(names)
    except Exception as e:
        return _safe_json_error(f"Ollama model refresh failed: {e}", 500)


@ROUTES.get("/orion4d/metaprompt/vision_scan_folder")
async def vision_scan_folder(request):
    raw = request.rel_url.query.get("path", DEFAULT_BATCH_FOLDER)
    custom_root = request.rel_url.query.get("root", "")
    recursive = request.rel_url.query.get("recursive", "false").lower() in {"1", "true", "yes", "on"}
    max_images = _parse_int(request.rel_url.query.get("max", 50), 50, 1, 10000)
    exts = _split_exts(request.rel_url.query.get("extensions", "png,jpg,jpeg,webp"))
    try:
        files = _scan_image_folder(raw, custom_root, recursive, max_images, exts)
        return web.json_response({
            "count": len(files),
            "folder_token": _tokenize_path(_resolve_tokens(raw, custom_root), custom_root),
            "files": [{"name": f["name"], "path_token": f["path_token"], "size": f["size"]} for f in files],
        })
    except Exception as e:
        return _safe_json_error(str(e), 400)


@ROUTES.get("/orion4d/metaprompt/vision_presets")
async def vision_presets(request):
    try:
        names = []
        for name in os.listdir(_VISION_PRESETS_DIR):
            if name.endswith(".json") and os.path.isfile(os.path.join(_VISION_PRESETS_DIR, name)):
                names.append(os.path.splitext(name)[0])
        names.sort(key=str.lower)
        return web.json_response({"presets": names, "folder": _VISION_PRESETS_DIR})
    except Exception as e:
        return _safe_json_error(str(e), 500)


@ROUTES.get("/orion4d/metaprompt/vision_preset")
async def vision_preset(request):
    name = request.rel_url.query.get("name", "")
    try:
        path = _preset_path(name)
        if not os.path.isfile(path):
            return _safe_json_error("Preset not found", 404)
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return web.json_response(_sanitize_settings(data))
    except Exception as e:
        return _safe_json_error(str(e), 400)


@ROUTES.post("/orion4d/metaprompt/vision_preset_save")
async def vision_preset_save(request):
    try:
        data = await request.json()
        name = data.get("name", "")
        settings = _settings_for_preset(data.get("settings") or {})
        path = _preset_path(name)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(settings, f, ensure_ascii=False, indent=2)
        return web.json_response({"ok": True, "name": os.path.splitext(os.path.basename(path))[0]})
    except Exception as e:
        return _safe_json_error(str(e), 400)


@ROUTES.post("/orion4d/metaprompt/vision_preset_delete")
async def vision_preset_delete(request):
    try:
        data = await request.json()
        path = _preset_path(data.get("name", ""))
        if os.path.isfile(path):
            os.remove(path)
        return web.json_response({"ok": True})
    except Exception as e:
        return _safe_json_error(str(e), 400)


# ---------------------------------------------------------------------------
# SpaghUI node
# ---------------------------------------------------------------------------
class PyCodeMax_ImageToPromptOllama:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vision_state_json": ("STRING", {"default": "{}", "multiline": False}),
                "vision_settings_json": ("STRING", {"default": "{}", "multiline": False}),
                "use_batch_folder": ("BOOLEAN", {"default": False}),
                "batch_folder_path": ("STRING", {"default": DEFAULT_BATCH_FOLDER, "multiline": False}),
            },
            "optional": {
                "image_1": ("IMAGE",),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("STRING", "STRING", "INT", "STRING")
    RETURN_NAMES = ("prompt", "prompts_json", "image_count", "status_json")
    FUNCTION = "process"
    CATEGORY = "Orion4D_MetaPrompt/"

    def _load_folder_images(self, state: dict[str, Any], batch_folder_path: str) -> list[dict[str, Any]]:
        custom_root = state.get("customRoot", "")
        folder = batch_folder_path or state.get("batchFolderPath") or DEFAULT_BATCH_FOLDER
        files = _scan_image_folder(
            folder,
            custom_root,
            bool(state.get("batchRecursive", False)),
            _parse_int(state.get("batchMaxImages", 50), 50, 1, 10000),
            _split_exts(state.get("batchExtensions", ["png", "jpg", "jpeg", "webp"])),
        )
        out = []
        for f in files:
            out.append({
                "source": f["path_token"],
                "filename": f["name"],
                "path_token": f["path_token"],
                "b64": _path_to_base64(f["path"], custom_root),
            })
        return out

    def process(self, vision_state_json="{}", vision_settings_json="{}", use_batch_folder=False, batch_folder_path=DEFAULT_BATCH_FOLDER, image_1=None, **kwargs):
        try:
            state = _sanitize_state(json.loads(vision_state_json or "{}"))
        except Exception:
            state = _sanitize_state({})
        try:
            settings = _sanitize_settings(json.loads(vision_settings_json or "{}"))
        except Exception:
            settings = _sanitize_settings({})

        # Visible node widgets are authoritative for the batch override.
        state["useBatchFolder"] = bool(use_batch_folder) or bool(state.get("useBatchFolder", False))
        if batch_folder_path:
            state["batchFolderPath"] = str(batch_folder_path)

        status: dict[str, Any] = {
            "enabled": bool(settings.get("enabled", False)),
            "batch_mode": bool(state.get("useBatchFolder", False)),
            "source_mode": "batch_folder" if state.get("useBatchFolder") else "connected_images",
            "processing_mode": "single",
            "model": settings.get("model", ""),
            "api_mode_requested": settings.get("apiMode", "auto"),
            "fallback_used": False,
            "empty_response": False,
            "error": "",
        }

        if not settings.get("enabled", False):
            status["message"] = "Image-to-prompt generation is disabled."
            return ("", "[]", 0, json.dumps(status, ensure_ascii=False, indent=2))

        try:
            if state.get("useBatchFolder", False):
                images = self._load_folder_images(state, state.get("batchFolderPath", DEFAULT_BATCH_FOLDER))
            else:
                images = _collect_connected_images(image_1)
        except Exception as e:
            status["error"] = str(e)
            return ("", "[]", 0, json.dumps(status, ensure_ascii=False, indent=2))

        status["image_count"] = len(images)
        status["image_sources"] = [img.get("source", f"image_{i+1}") for i, img in enumerate(images)]
        status["image_payload_bytes"] = [len(img.get("b64", "")) for img in images]
        status["image_payload_format"] = "jpeg_base64"
        if not images:
            status["error"] = "No valid image source was found."
            return ("", "[]", 0, json.dumps(status, ensure_ascii=False, indent=2))

        processing_mode = "batch" if state.get("useBatchFolder", False) else "single"
        status["processing_mode"] = processing_mode

        prompts: list[dict[str, Any]] = []
        main_prompt = ""

        try:
            # v18: single-image input only. Batch folder still processes each image
            # independently, but connected-input mode always performs one vision call.
            for i, img in enumerate(images, start=1):
                out, debug = _vision_generate(settings, state, [img["b64"]], processing_mode="separate")
                if i == 1:
                    status.update(debug)
                prompts.append({
                    "index": i,
                    "source": img.get("source", f"image_{i}"),
                    "filename": img.get("filename", ""),
                    "path": img.get("path_token", ""),
                    "prompt": out,
                })
            main_prompt = prompts[0]["prompt"] if prompts else ""
        except Exception as e:
            status["error"] = str(e)
            if settings.get("fallbackOnEmpty", True):
                status["fallback_used"] = True
                main_prompt = _fallback_prompt(settings)
                prompts = [{"index": 1, "source": "fallback", "prompt": main_prompt}]
            else:
                raise

        status["processed_images"] = len(images)
        status["output_chars"] = len(main_prompt)
        return (
            main_prompt,
            json.dumps(prompts, ensure_ascii=False, indent=2),
            len(images),
            json.dumps(status, ensure_ascii=False, indent=2),
        )


NODE_CLASS_MAPPINGS = {"PyCodeMax_ImageToPromptOllama": PyCodeMax_ImageToPromptOllama}
NODE_DISPLAY_NAME_MAPPINGS = {"PyCodeMax_ImageToPromptOllama": "🖼️ ImageToPrompt Ollama"}

# --- END OF FILE image_to_prompt_ollama.py ---
