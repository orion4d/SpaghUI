"""Media and model selection for RIFE. No global upload or model settings."""
import os
from pathlib import Path

from media_files import save_upload_stream
from model_paths import read_settings, resolve_model
from node_extensions import Routes, web

from .weights import available

ROUTES = Routes()
VIDEO_EXTENSIONS = (".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v")
MODELS = (
    ("rife/rife_v4.26.safetensors", "RIFE 4.26"),
    ("rife/rife_v4.26_heavy.safetensors", "RIFE 4.26 Heavy"),
    ("rife/rife_v4.25.safetensors", "RIFE 4.25"),
    ("rife/rife_v4.25_lite.safetensors", "RIFE 4.25 Lite"),
    ("rife/rife_v4.25_heavy.safetensors", "RIFE 4.25 Heavy"),
)


@ROUTES.get("/api/rife/models")
def installed_models(request):
    settings = read_settings()
    models = []
    for key, label in MODELS:
        path = resolve_model("diffusion_models", key, data=settings)
        if available(path):
            models.append({"path": key, "label": label})
    return web.json_response({"models": models})


@ROUTES.post("/api/rife/pick-video")
async def pick_video(request):
    # The browser only requests the dialog. File paths always come from the native picker.
    if await request.json() != {}:
        raise ValueError("Choose a video using the native picker.")
    # Import lazily because SpaghUI discovers nodes while importing its server.
    from spaghui_app import server
    selected, order = server.run_picker(server.media_start("video", Path.home()),
                                        "Open RIFE video", "video", VIDEO_EXTENSIONS)
    if not selected:
        return web.json_response({})
    path = Path(selected)
    if path.suffix.lower() not in VIDEO_EXTENSIONS or not path.is_file():
        raise ValueError("Choose an existing MP4, MOV, MKV, WebM, AVI or M4V video.")
    try:
        with path.open("rb") as stream:
            length = os.fstat(stream.fileno()).st_size
            if not length:
                raise ValueError("The selected video is empty.")
            # SpaghUI's normal content-addressed store reads one MiB at a time.
            key = save_upload_stream(stream, length, path.name)
    except OSError as exc:
        raise ValueError("Cannot import the video. Check read access and free space in data/files.") from exc
    server.remember_media_directory("video", path.parent, order)
    return web.json_response({"key": key, "label": path.name}, status=201)
