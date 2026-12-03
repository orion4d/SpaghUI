# --- START OF FILE metaprompt_ollama.py ---
# MetaPrompt Ollama - Orion4D_MetaPrompt v10
#
# Second node: same compact MetaPrompt output node, with optional Ollama
# prompt enrichment at SpaghUI run time. Image-to-prompt has deliberately
# been removed from this node; it will be handled by a dedicated vision node.

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from typing import Any

from node_extensions import web
from .api import ROUTES

from .metaprompt import PyCodeMax_MetaPrompt

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
_NODE_DIR = os.path.dirname(os.path.abspath(__file__))
_PRESETS_DIR = os.path.join(_NODE_DIR, "ollama_presets")
os.makedirs(_PRESETS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Small helpers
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
    safe = _safe_preset_name(name)
    return os.path.join(_PRESETS_DIR, safe + ".json")


def _sanitize_ollama_settings(settings: dict[str, Any] | None) -> dict[str, Any]:
    """Persist only model/options/prompt-engineering settings. No input prompt."""
    settings = settings or {}
    return {
        "enabled": bool(settings.get("enabled", False)),
        "url": _clean_url(settings.get("url", DEFAULT_OLLAMA_URL)),
        "model": str(settings.get("model", "") or ""),
        "temperature": str(settings.get("temperature", "0.7") or "0.7"),
        "numPredict": str(settings.get("numPredict", "512") or "512"),
        "keepAlive": str(settings.get("keepAlive", "5m") or "5m"),
        "system": str(settings.get("system", "") or ""),
        "instruction": str(settings.get("instruction", "") or ""),
        "seedMode": str(settings.get("seedMode", "off") or "off"),
        "seed": str(settings.get("seed", "0") or "0"),
        "retryIdentical": bool(settings.get("retryIdentical", True)),
        "apiMode": str(settings.get("apiMode", "auto") or "auto"),
        "fallbackOnEmpty": bool(settings.get("fallbackOnEmpty", True)),
    }


def _ollama_options(settings: dict[str, Any]) -> dict[str, Any]:
    options: dict[str, Any] = {}
    temp = str(settings.get("temperature", "")).strip().replace(",", ".")
    num = str(settings.get("numPredict", "")).strip()
    if temp != "":
        options["temperature"] = float(temp)
    if num != "":
        options["num_predict"] = int(float(num))

    seed_mode = str(settings.get("seedMode", "off") or "off").strip().lower()
    if seed_mode in {"fixed", "randomize"}:
        if seed_mode == "randomize":
            seed = random.randint(0, 2 ** 31 - 1)
        else:
            seed_raw = str(settings.get("seed", "0") or "0").strip()
            seed = int(float(seed_raw)) if seed_raw else 0
        options["seed"] = max(0, min(seed, 2 ** 31 - 1))
    return options


def _normalize_prompt_for_compare(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip()).lower()


def _build_ollama_prompt(settings: dict[str, Any], source_prompt: str, retry: bool = False) -> str:
    instruction = str(settings.get("instruction", "") or "").strip()
    source_prompt = str(source_prompt or "").strip()
    retry_line = ""
    if retry:
        retry_line = "\nIMPORTANT: The previous answer was unchanged or empty. Rewrite and enrich the prompt; do not return the source prompt verbatim."
    if instruction:
        return f"{instruction}{retry_line}\n\nPROMPT:\n{source_prompt}"
    if retry:
        return f"Rewrite and enrich this prompt. Do not return it unchanged.\n\nPROMPT:\n{source_prompt}"
    return source_prompt


def _parse_ollama_response(raw: str, mode: str) -> str:
    """Extract text from Ollama /api/generate or /api/chat responses."""
    parsed = json.loads(raw) if raw else {}
    if mode == "chat":
        msg = parsed.get("message") or {}
        if isinstance(msg, dict):
            return str(msg.get("content", "") or "").strip()
        return ""
    return str(parsed.get("response", "") or "").strip()


def _ollama_request(settings: dict[str, Any], source_prompt: str, *, mode: str, timeout_seconds: int = 300, retry: bool = False, force_seed_off: bool = False) -> str:
    model = str(settings.get("model", "") or "").strip()
    if not model:
        raise RuntimeError("MetaPrompt Ollama is enabled but no Ollama model is selected.")

    prompt = _build_ollama_prompt(settings, source_prompt, retry=retry)
    options = _ollama_options(settings)
    if force_seed_off and "seed" in options:
        options = dict(options)
        options.pop("seed", None)

    if mode == "chat":
        messages = []
        system = str(settings.get("system", "") or "").strip()
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "keep_alive": str(settings.get("keepAlive", "5m") or "5m"),
        }
        endpoint = "/api/chat"
    else:
        payload = {
            "model": model,
            "system": str(settings.get("system", "") or ""),
            "prompt": prompt,
            "stream": False,
            "keep_alive": str(settings.get("keepAlive", "5m") or "5m"),
        }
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
            return _parse_ollama_response(raw, mode)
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


def _candidate_modes(settings: dict[str, Any]) -> list[str]:
    mode = str(settings.get("apiMode", "auto") or "auto").strip().lower()
    if mode == "chat":
        return ["chat"]
    if mode == "generate":
        return ["generate"]
    return ["chat", "generate"]


def _try_ollama_candidates(settings: dict[str, Any], source_prompt: str, *, retry: bool, timeout_seconds: int) -> tuple[str, str]:
    errors = []
    # First try with the requested seed mode. If the model returns nothing and a seed
    # was supplied, retry once without the seed. Some local models are more stable
    # when Ollama controls sampling itself.
    force_seed_variants = [False]
    if str(settings.get("seedMode", "off") or "off").lower() in {"fixed", "randomize"}:
        force_seed_variants.append(True)

    for force_seed_off in force_seed_variants:
        for mode in _candidate_modes(settings):
            try:
                out = _ollama_request(
                    settings,
                    source_prompt,
                    mode=mode,
                    timeout_seconds=timeout_seconds,
                    retry=retry,
                    force_seed_off=force_seed_off,
                )
                label = mode + (" without seed" if force_seed_off else "")
                if out:
                    return out, label
                errors.append(f"{mode}{' without seed' if force_seed_off else ''}: empty response")
            except Exception as e:
                errors.append(f"{mode}{' without seed' if force_seed_off else ''}: {e}")
    return "", "; ".join(errors)


def _ollama_generate_sync(settings: dict[str, Any], source_prompt: str, timeout_seconds: int = 300) -> tuple[str, dict[str, Any]]:
    debug: dict[str, Any] = {"attempts": []}

    first, first_info = _try_ollama_candidates(settings, source_prompt, retry=False, timeout_seconds=timeout_seconds)
    debug["attempts"].append(first_info)
    if first and _normalize_prompt_for_compare(first) != _normalize_prompt_for_compare(source_prompt):
        debug["used"] = first_info
        return first, debug

    if settings.get("retryIdentical", True):
        second, second_info = _try_ollama_candidates(settings, source_prompt, retry=True, timeout_seconds=timeout_seconds)
        debug["attempts"].append(second_info)
        if second and _normalize_prompt_for_compare(second) != _normalize_prompt_for_compare(source_prompt):
            debug["used"] = second_info
            return second, debug
        if second:
            debug["used"] = second_info
            debug["unchanged"] = True
            return second, debug

    if first:
        debug["used"] = first_info
        debug["unchanged"] = True
        return first, debug

    if settings.get("fallbackOnEmpty", True):
        debug["fallback"] = "source_prompt"
        return source_prompt, debug

    raise RuntimeError("Ollama returned an empty response. Attempts: " + " | ".join(str(x) for x in debug.get("attempts", []) if x))


async def _ollama_get_json(url: str, endpoint: str, timeout_seconds: int = 20) -> dict[str, Any]:
    full_url = _clean_url(url) + endpoint
    request = urllib.request.Request(full_url, method="GET")
    with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
        return json.loads(response.read().decode("utf-8"))



# ---------------------------------------------------------------------------
# API : Ollama model list
# ---------------------------------------------------------------------------
@ROUTES.get("/orion4d/metaprompt/ollama_models")
async def metaprompt_ollama_models(request):
    """Return installed Ollama models from /api/tags."""
    url = request.rel_url.query.get("url", DEFAULT_OLLAMA_URL)
    try:
        data = await _ollama_get_json(url, "/api/tags")
        models = []
        for m in data.get("models", []):
            name = m.get("model") or m.get("name") or ""
            if not name:
                continue
            details = m.get("details", {}) or {}
            models.append({
                "name": name,
                "modified_at": m.get("modified_at", ""),
                "size": m.get("size", 0),
                "details": details,
            })
        return web.json_response({"models": models})
    except Exception as e:
        return _safe_json_error(f"Ollama connection error: {e}", 502)


# ---------------------------------------------------------------------------
# API : Ollama presets stored on disk
# ---------------------------------------------------------------------------
@ROUTES.get("/orion4d/metaprompt/ollama_presets")
async def metaprompt_ollama_presets(request):
    try:
        presets = []
        for name in sorted(os.listdir(_PRESETS_DIR), key=str.lower):
            if not name.lower().endswith(".json"):
                continue
            presets.append(name[:-5])
        return web.json_response({"presets": presets, "folder": _PRESETS_DIR})
    except Exception as e:
        return _safe_json_error(str(e), 500)


@ROUTES.get("/orion4d/metaprompt/ollama_preset")
async def metaprompt_ollama_preset(request):
    try:
        name = request.rel_url.query.get("name", "")
        path = _preset_path(name)
        if not os.path.isfile(path):
            return _safe_json_error("Preset not found", 404)
        with open(path, "r", encoding="utf-8") as f:
            settings = json.load(f)
        return web.json_response({"name": _safe_preset_name(name), "settings": _sanitize_ollama_settings(settings)})
    except Exception as e:
        return _safe_json_error(str(e), 500)


@ROUTES.post("/orion4d/metaprompt/ollama_preset_save")
async def metaprompt_ollama_preset_save(request):
    try:
        data = await request.json()
        name = _safe_preset_name(data.get("name", ""))
        settings = _sanitize_ollama_settings(data.get("settings", {}))
        path = _preset_path(name)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(settings, f, ensure_ascii=False, indent=2)
        return web.json_response({"ok": True, "name": name, "folder": _PRESETS_DIR})
    except Exception as e:
        return _safe_json_error(str(e), 500)


@ROUTES.post("/orion4d/metaprompt/ollama_preset_delete")
async def metaprompt_ollama_preset_delete(request):
    try:
        data = await request.json()
        name = _safe_preset_name(data.get("name", ""))
        path = _preset_path(name)
        if os.path.isfile(path):
            os.remove(path)
        return web.json_response({"ok": True, "name": name})
    except Exception as e:
        return _safe_json_error(str(e), 500)


# ---------------------------------------------------------------------------
# Node SpaghUI
# ---------------------------------------------------------------------------
class PyCodeMax_MetaPromptOllama(PyCodeMax_MetaPrompt):
    """
    MetaPrompt Ollama — same block/list builder as MetaPrompt. When enabled,
    the final prompt is enriched through the selected Ollama model during the
    SpaghUI run.
    """

    CATEGORY = "Orion4D_MetaPrompt/"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "metaprompt_state_json": ("STRING", {"default": "{}", "multiline": False}),
                "metaprompt_ollama_settings_json": ("STRING", {"default": "{}", "multiline": False}),
            },
            "hidden": {
                "unique_id": "UNIQUE_ID",
            }
        }

    @classmethod
    def IS_CHANGED(cls, metaprompt_state_json="{}", metaprompt_ollama_settings_json="{}", **kwargs):
        try:
            settings = _sanitize_ollama_settings(json.loads(metaprompt_ollama_settings_json or "{}"))

            # When Ollama is enabled, force this node to run on every queue.
            # Otherwise SpaghUI may reuse a cached output and it looks like
            # Ollama "sometimes does nothing", especially with the same source
            # prompt or with seed/randomized list changes.
            if settings.get("enabled", False):
                return float("nan")

            base_hash = PyCodeMax_MetaPrompt.IS_CHANGED(metaprompt_state_json)
            data_to_hash = {
                "base": base_hash,
                "ollama": settings,
            }
            return hashlib.md5(
                json.dumps(data_to_hash, sort_keys=True, ensure_ascii=False).encode("utf-8")
            ).hexdigest()
        except Exception:
            return float("nan")

    def process(self, metaprompt_state_json="{}", metaprompt_ollama_settings_json="{}", **kwargs):
        base_prompt, base_lines_json, base_count = super().process(metaprompt_state_json=metaprompt_state_json, **kwargs)

        try:
            settings = _sanitize_ollama_settings(json.loads(metaprompt_ollama_settings_json or "{}"))
        except Exception:
            settings = _sanitize_ollama_settings({})

        if not settings.get("enabled", False):
            return (base_prompt, base_lines_json, base_count)

        if not str(base_prompt or "").strip():
            return (base_prompt, base_lines_json, base_count)

        enriched, debug = _ollama_generate_sync(settings, base_prompt)

        meta = {
            "source_prompt": base_prompt,
            "ollama_enabled": True,
            "model": settings.get("model", ""),
            "apiMode": settings.get("apiMode", "auto"),
            "seedMode": settings.get("seedMode", "off"),
            "fallbackOnEmpty": settings.get("fallbackOnEmpty", True),
            "result": enriched,
            "debug": debug,
        }
        return (enriched, json.dumps(meta, ensure_ascii=False), 1)


NODE_CLASS_MAPPINGS = {"PyCodeMax_MetaPromptOllama": PyCodeMax_MetaPromptOllama}
NODE_DISPLAY_NAME_MAPPINGS = {"PyCodeMax_MetaPromptOllama": "🧠 MetaPrompt Ollama"}

# --- END OF FILE metaprompt_ollama.py ---
