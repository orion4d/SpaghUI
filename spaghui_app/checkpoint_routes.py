"""HTTP requests for checkpoint and depth weights, LoRA metadata and previews."""
import io
import json
from pathlib import Path
from urllib.parse import parse_qs

from PIL import Image

import imaging
import model_paths
from diffusion.values import COMPONENT_FOLDERS
from spaghui_app.media_picker import depth_weights


def handle_get(handler, path, query_string, catalog):
    if "model_only_lora_stack" in catalog and path in {"/api/loras", "/api/loras/info", "/api/loras/preview"}:
        from nodes.model_only_lora_stack.files import IMAGE_EXTENSIONS, companion, list_loras, lora_path, read_triggers

        try:
            if path == "/api/loras":
                handler.json(200, {"files": list_loras()})
            else:
                query = parse_qs(query_string, max_num_fields=1)
                model = lora_path(query.get("name", [""])[0])
                preview = companion(model, IMAGE_EXTENSIONS)
                if path == "/api/loras/info":
                    trigger, source = read_triggers(model)
                    handler.json(200, {"preview": preview is not None, "trigger": trigger, "source": source})
                elif preview is None:
                    handler.json(404, {"error": "LoRA preview not found."})
                else:
                    image = imaging.read_image(preview)
                    image.thumbnail((320, 320), Image.Resampling.LANCZOS)
                    handler.reply(200, "image/png", imaging.png(image))
        except FileNotFoundError as exc:
            handler.json(404, {"error": str(exc)})
        except (ValueError, OSError, RuntimeError, Image.DecompressionBombError) as exc:
            handler.json(400, {"error": str(exc)})
        return True
    return False


def handle_post(handler, path, length, catalog, pick_directory):
    if path in {"/api/depth-weights", "/api/depth-weights/pick"}:
        if handler.headers.get_content_type() != "application/json" or not 0 < length <= 1024:
            raise ValueError("Invalid depth weights request.")
        payload = json.load(io.BytesIO(handler.rfile.read(length)))
        kind = payload.get("kind") if isinstance(payload, dict) else None
        handler.json(200, depth_weights(kind, path.endswith("/pick")))
        return True
    if path in {"/api/checkpoints", "/api/checkpoints/pick"}:
        if handler.headers.get_content_type() != "application/json" or not 0 < length <= 32 * 1024:
            raise ValueError("Invalid checkpoint request.")
        payload = json.load(io.BytesIO(handler.rfile.read(length)))
        if not isinstance(payload, dict) or not isinstance(payload.get("kind"), str):
            raise ValueError("Invalid checkpoint type.")
        folder = COMPONENT_FOLDERS.get(payload["kind"])
        raw = payload.get("path")
        if folder is None or not isinstance(raw, str):
            raise ValueError("Invalid checkpoint selection.")
        try:
            candidate = Path(raw).expanduser()
            absolute = candidate.is_absolute()
            selected_file = model_paths.resolve_model(folder, raw) if raw.strip() else None
        except (OSError, ValueError, RuntimeError):
            # An invalid imported path must not disable the picker.
            # Never resolve a parent traversal or change a saved selection.
            selected_file = None
            absolute = False
        initial = selected_file.parent if selected_file and selected_file.is_file() else model_paths.preferred_directory(folder)
        if path.endswith("/pick"):
            label = "VAE" if payload["kind"] == "vae" else "Model"
            chosen = pick_directory(initial, f"Choose {label}", "checkpoint")
            handler.json(200, {"path": model_paths.relative_choice(folder, chosen) if chosen else None})
        elif absolute:
            directory = candidate.parent
            files = sorted((entry.name for entry in directory.iterdir() if entry.is_file()
                            and entry.suffix.lower() == ".safetensors"), key=str.casefold) if directory.is_dir() else []
            handler.json(200, {"directory": str(directory), "files": files,
                            "projectDefault": False, "selected": candidate.name})
        else:
            files = model_paths.list_models(folder)
            handler.json(200, {"directory": str(initial), "files": files,
                            "projectDefault": True, "selected": raw.replace("\\", "/")})
        return True
    if "model_only_lora_stack" in catalog and path == "/api/loras/pick":
        from nodes.model_only_lora_stack.files import lora_path

        if handler.headers.get_content_type() != "application/json" or not 0 < length <= 32 * 1024:
            raise ValueError("Invalid LoRA picker request.")
        payload = json.load(io.BytesIO(handler.rfile.read(length)))
        if not isinstance(payload, dict) or not isinstance(payload.get("path"), str):
            raise ValueError("Invalid LoRA path.")
        initial = model_paths.resolve_model("loras", payload["path"]) if payload["path"] else None
        directory = initial.parent if initial and initial.is_file() else model_paths.preferred_directory("loras")
        chosen = pick_directory(directory, "Choose a LoRA", "checkpoint")
        if chosen:
            chosen = model_paths.relative_choice("loras", lora_path(chosen))
        handler.json(200, {"path": chosen})
        return True
    return False
