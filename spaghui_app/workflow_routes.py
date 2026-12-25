"""Workflow library, file import and export endpoints."""
import io
import json
from urllib.parse import parse_qs

from PIL import Image

import imaging
from media_files import decode_base64
from spaghui_app.media_picker import MAX_IMAGE_UPLOAD
from workflow_files import NameConflict, browse as browse_workflows, folder_path, manage as manage_workflows
from workflow_files import read as read_workflow


def list_or_read(handler, query_string, store):
    try:
        query = parse_qs(query_string, max_num_fields=2, keep_blank_values=True)
        folder = query.get("folder", [""])[0]
        if "name" not in query:
            handler.json(200, browse_workflows(store.root, folder))
        else:
            result = read_workflow(folder_path(store.root, folder), query["name"][0])
            store.validate(result["workflow"])
            handler.json(200, {**result, "folder": folder})
    except FileNotFoundError:
        handler.json(404, {"error": "Workflow not found."})
    except (OSError, ValueError, RuntimeError) as exc:
        handler.json(400, {"error": str(exc)})


def read_image(handler, length, validate):
    if handler.headers.get_content_type() != "application/octet-stream" or not 0 < length <= MAX_IMAGE_UPLOAD:
        raise ValueError("Image uploads are limited to 160 MiB.")
    with Image.open(io.BytesIO(handler.rfile.read(length)), formats=("PNG", "JPEG", "WEBP", "TIFF")) as image:
        workflow = imaging.read_workflow(image)
    validate(workflow)
    handler.json(200, {"workflow": workflow})


def manage(handler, request, store):
    try:
        handler.json(200, manage_workflows(store.root, request, sanitize=store.sanitized_workflow_copy))
    except (NameConflict, FileExistsError):
        handler.json(409, {"error": "An item already has that name."})


def export(handler, path, request, store):
    graph = store.sanitized_workflow_copy(request.get("workflow"))
    if path.endswith("/export-image"):
        raw = request.get("image")
        if not isinstance(raw, str):
            raise ValueError("The workflow screenshot is missing.")
        handler.reply(200, "image/png", imaging.png(imaging.decode(decode_base64(raw)), graph))
    else:
        blob = (json.dumps(graph, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
        if len(blob) > imaging.WORKFLOW_LIMIT:
            blob = json.dumps(graph, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
        handler.reply(200, "application/json; charset=utf-8", blob)


def save(handler, request, store):
    workflow = request.get("workflow")
    store.validate(workflow)
    try:
        result = store.save_public_workflow(
            request.get("folder", ""), request.get("name"), workflow, request.get("expected")
        )
        handler.json(200, result)
    except NameConflict as conflict:
        handler.json(409, {"name": conflict.name, "version": conflict.version,
                           "error": "A workflow with that name already exists."})
