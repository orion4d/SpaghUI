"""HTTP endpoints for model downloads and shared or per-engine folders."""
import io
import json
from pathlib import Path

import model_paths
from diffusion.values import COMPONENT_FOLDERS


def handle_get(handler, path, query_string, downloads):
    if path.startswith("/api/model-manager/"):
        try:
            operation = path.rsplit("/", 1)[-1]
            handlers = {"catalog": downloads.catalogue, "status": downloads.status,
                        "installed": downloads.inventory}
            if operation not in handlers:
                handler.json(404, {"error": "Unknown model manager operation."})
            elif operation == "status":
                since = query_string.removeprefix("since=") if query_string.startswith("since=") else None
                handler.json(200, downloads.status(since))
            else:
                handler.json(200, handlers[operation]())
        except (ValueError, OSError, RuntimeError) as exc:
            handler.json(400, {"error": str(exc)[:500]})
        return True
    if path == "/api/model-paths":
        try:
            handler.json(200, model_paths.status(COMPONENT_FOLDERS.values()))
        except (OSError, ValueError, RuntimeError) as exc:
            handler.json(400, {"error": str(exc)})
        return True
    return False


def manager_post(handler, path, length, downloads):
    if handler.headers.get_content_type() != "application/json" or not 0 < length <= 2 * 1024 * 1024:
        raise ValueError("Invalid model manager request.")
    payload = json.loads(handler.rfile.read(length))
    if not isinstance(payload, dict):
        raise ValueError("Invalid model manager payload.")
    handlers = {"enqueue": downloads.enqueue, "action": downloads.action,
                "token": downloads.configure_token, "workflow": downloads.workflow,
                "size": downloads.lookup, "remove": handler.remove_model}
    operation = path.rsplit("/", 1)[-1]
    if operation not in handlers:
        handler.json(404, {"error": "Unknown model manager operation."})
    else:
        try:
            handler.json(200, handlers[operation](payload))
        except (TypeError, KeyError) as exc:
            raise ValueError("Invalid model manager payload.") from exc


def engine_post(handler, path, length, folders, pick_directory, save_directory):
    if handler.headers.get_content_type() != "application/json" or not 0 < length <= 32 * 1024:
        raise ValueError("Invalid directory picker request.")
    payload = json.load(io.BytesIO(handler.rfile.read(length)))
    if not isinstance(payload, dict):
        raise ValueError("Invalid directory picker request.")
    kind = payload.get("kind", "tensorrt")
    if not isinstance(kind, str) or kind not in folders.formats:
        raise ValueError("Invalid model type.")
    if path == "/api/models/pick":
        handler.json(200, {"path": pick_directory(folders.directory(kind), "Choose Model Directory")})
    elif "path" in payload:
        handler.json(200, save_directory(kind, payload["path"]))
    else:
        raise ValueError("Directory path is missing.")


def paths_post(handler, path, length, folders, pick_directory, downloads, jobs_busy):
    if handler.headers.get_content_type() != "application/json" or not 0 < length <= 128 * 1024:
        raise ValueError("Invalid model paths request.")
    payload = json.load(io.BytesIO(handler.rfile.read(length)))
    if path.endswith("/pick"):
        if not isinstance(payload, dict) or not isinstance(payload.get("key"), str):
            raise ValueError("Invalid model folder selection.")
        key = payload["key"]
        if key != "root" and key not in model_paths.categories(COMPONENT_FOLDERS.values()):
            raise ValueError("Unknown model folder.")
        current = payload.get("path", "")
        if not isinstance(current, str) or len(current) > 4096:
            raise ValueError("Invalid directory path.")
        initial = Path(current).expanduser() if current else None
        if initial is None or not initial.is_absolute() or not initial.is_dir():
            initial = folders.root if key == "root" else model_paths.preferred_directory(key)
        handler.json(200, {"path": pick_directory(initial, "Choose Model Directory")})
    else:
        if not folders.run_lock.acquire(blocking=False):
            raise ValueError("Finish current workflows before changing model paths.")
        try:
            if jobs_busy():
                raise ValueError("Finish current workflows or installation before changing model paths.")
            with downloads.lock:
                if downloads.has_pending():
                    raise ValueError("Finish or cancel pending model downloads before changing model paths.")
                handler.json(200, model_paths.save_settings(payload, COMPONENT_FOLDERS.values()))
        finally:
            folders.run_lock.release()
