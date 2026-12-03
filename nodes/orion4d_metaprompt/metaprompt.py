"""MetaPrompt's list/text builder, adapted to SpaghUI's local package routes."""
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import random

from app_paths import PROJECT_ROOT
from node_extensions import web
from .api import ROUTES

_COMFY_ROOT = str(PROJECT_ROOT)  # Legacy workflow token, resolved to SpaghUI.
_PACKAGE_ROOT = Path(__file__).resolve().parent
MAX_SEED = 2147483647


def _resolve_tokens(path, custom_root=""):
    value = str(path or "{PACKAGE}").replace("{COMFY}", _COMFY_ROOT)
    value = value.replace("{PACKAGE}", str(_PACKAGE_ROOT))
    value = value.replace("{CUSTOM}", str(custom_root or _PACKAGE_ROOT))
    return str(Path(value).expanduser().resolve())


def _is_safe_path(path, custom_root=""):
    resolved = Path(path).resolve()
    roots = [PROJECT_ROOT.resolve(), _PACKAGE_ROOT]
    if custom_root:
        roots.append(Path(_resolve_tokens(custom_root)).resolve())
    return any(resolved.is_relative_to(root) for root in roots)


def _tokenize_path(path, custom_root=""):
    resolved = Path(path).resolve()
    for root, token in [(_PACKAGE_ROOT, "{PACKAGE}"), (PROJECT_ROOT.resolve(), "{COMFY}")]:
        if resolved.is_relative_to(root):
            relative = resolved.relative_to(root).as_posix()
            return token + ("/" + relative if relative != "." else "")
    return str(resolved)


def _read_lines(path, root=""):
    path = Path(_resolve_tokens(path, root))
    if not _is_safe_path(path, root) or path.suffix.lower() not in {".txt", ".csv"}:
        raise ValueError("Choose a TXT or CSV file inside the selected root.")
    if path.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("Prompt lists are limited to 16 MiB.")
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")
    rows = [", ".join(cell.strip() for cell in row if cell.strip()) for row in csv.reader(io.StringIO(text))] if path.suffix.lower() == ".csv" else text.splitlines()
    return [line.strip() for line in rows if line.strip() and not line.lstrip().startswith("#")]


@ROUTES.get("/orion4d/metaprompt/comfy_root")
async def comfy_root(request):
    return web.json_response({"root": _COMFY_ROOT, "package": str(_PACKAGE_ROOT),
                              "tokens": ["{COMFY}", "{PACKAGE}", "{CUSTOM}"],
                              "token_values": {"{COMFY}": _COMFY_ROOT, "{PACKAGE}": str(_PACKAGE_ROOT)}})


@ROUTES.get("/orion4d/metaprompt/list_dir")
async def list_dir(request):
    custom = request.query.get("root", "")
    path = Path(_resolve_tokens(request.query.get("path", "{PACKAGE}/lists"), custom))
    if not _is_safe_path(path, custom) or not path.is_dir():
        raise ValueError("Folder is outside the selected root or does not exist.")
    dirs, files = [], []
    for item in sorted(path.iterdir(), key=lambda item: item.name.casefold()):
        if not _is_safe_path(item, custom):
            continue
        info = {"name": item.name, "path": str(item), "path_token": _tokenize_path(item, custom), "ext": item.suffix.lower()}
        if item.is_dir():
            dirs.append(info)
        elif item.suffix.lower() in {".txt", ".csv"}:
            files.append(info)
    return web.json_response({"current": str(path), "current_token": _tokenize_path(path, custom),
                              "parent": str(path.parent) if _is_safe_path(path.parent, custom) and path.parent != path else "",
                              "dirs": dirs, "files": files})


@ROUTES.get("/orion4d/metaprompt/read_file")
async def read_file(request):
    lines = _read_lines(request.query.get("path", ""), request.query.get("root", ""))
    return web.json_response({"lines": lines, "count": len(lines)})


class PyCodeMax_MetaPrompt:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"metaprompt_state_json": ("STRING", {"default": "{}", "multiline": False})},
                "hidden": {"unique_id": "UNIQUE_ID"}}

    RETURN_TYPES = ("STRING", "STRING", "INT")
    RETURN_NAMES = ("prompt", "lines_json", "active_blocks")
    FUNCTION = "process"

    @classmethod
    def IS_CHANGED(cls, metaprompt_state_json="{}", **kwargs):
        return hashlib.sha256(metaprompt_state_json.encode()).hexdigest()

    def process(self, metaprompt_state_json="{}", **kwargs):
        state = json.loads(metaprompt_state_json or "{}")
        if not isinstance(state, dict):
            raise ValueError("MetaPrompt state must be an object.")
        root = state.get("customRoot", "")
        groups = state.get("groups", [])
        parts, separators = [], []
        for index, group in enumerate(groups):
            if not group.get("enabled", True):
                continue
            group = dict(group)
            if group.get("kind") == "text":
                part = str(group.get("text", ""))
            else:
                lines = _read_lines(group["file_path"], root) if group.get("file_path") else group.get("lines", [])
                part = str(group.get("edited_line", "")).strip()
                if not part:
                    mode = group.get("seed_mode", "select")
                    seed = max(0, min(MAX_SEED, int(group.get("seed", 0))))
                    if lines:
                        if mode == "randomize":
                            selected = ((seed * 1664525 + 1013904223) & 0xffffffff) % len(lines)
                        elif mode == "increment":
                            selected = seed % len(lines)
                        elif mode == "decrement":
                            selected = len(lines) - 1 - seed % len(lines)
                        else:
                            selected = min(len(lines) - 1, max(0, int(group.get("selected_index", 0))))
                        part = str(lines[selected])
                        group.update(selected_index=selected, cached_line=part, line_count=len(lines))
                    else:
                        part = str(group.get("cached_line", ""))
            if not part.strip():
                continue
            parts.append(part)
            separators.append(str(group.get("separator", ", ")).replace("\\n", "\n").replace("\\t", "\t"))
        prompt = "".join(("" if index == 0 else separators[index-1]) + part for index, part in enumerate(parts))
        if state.get("previewOverride", "") != "":
            prompt = str(state["previewOverride"])
        return prompt, json.dumps(parts, ensure_ascii=False), len(parts)


NODE_CLASS_MAPPINGS = {"PyCodeMax_MetaPrompt": PyCodeMax_MetaPrompt}

def prepare_prompt_queue(params):
    state = json.loads(params.get("metaprompt_state_json", "{}") or "{}")
    for group in state.get("groups", []):
        if group.get("kind") == "text" or not group.get("enabled", True):
            continue
        seed = max(0, min(MAX_SEED, int(group.get("seed", 0))))
        mode = group.get("seed_mode", "select")
        if mode == "randomize":
            group["seed"] = random.randint(0, MAX_SEED - 1)
        elif mode == "increment":
            group["seed"] = (seed + 1) % MAX_SEED
        elif mode == "decrement":
            group["seed"] = max(0, seed - 1)
    return {"metaprompt_state_json": json.dumps(state, ensure_ascii=False)}
