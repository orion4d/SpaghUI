"""Native file dialogs and per-media folder preferences shared by the server and nodes."""

import json
import os
import subprocess
import sys
import threading
from itertools import count
from pathlib import Path
from tempfile import NamedTemporaryFile

from app_paths import APP_ROOT, PROJECT_ROOT
from media_files import MAX_UPLOAD, save_upload_stream
import model_paths
from nodes.source import store_asset
from sound_values import AUDIO_EXTENSIONS
from studio_log import log

PICKER_LOCK = threading.Lock()
MEDIA_DIRS = PROJECT_ROOT / "data" / "media_picker.json"
MEDIA_DIRS_LOCK = threading.Lock()
MEDIA_SELECTIONS = count(1)
MEDIA_LAST_SUCCESS = {}
VIDEO_EXTENSIONS = (".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v")
MAX_AUDIO_UPLOAD = 256 * 1024 * 1024
MAX_IMAGE_UPLOAD = 160 * 1024 * 1024

DEPTH_PICKERS = {
    "depth_anything_v2": "Depth Anything V2",
    "depth_anything_3": "Depth Anything 3",
    "video_depth_anything": "Video Depth Anything",
}


def depth_weights(kind, pick):
    from nodes.depth_anything.checkpoints import SUFFIXES, directories, listing, selection

    if not isinstance(kind, str) or kind not in DEPTH_PICKERS:
        raise ValueError("Invalid depth model family.")
    saved = media_start(kind, None)
    if not pick:
        return {"models": listing(kind, saved)}
    initial = saved or next((p for p in directories(kind) if p.is_dir()), None)
    chosen, order = run_picker(initial or model_paths.preferred_directory("diffusion_models"),
                               f"Choose {DEPTH_PICKERS[kind]} weights", "depth", SUFFIXES)
    if not chosen:
        return {"path": None}
    file = Path(chosen)
    if not file.is_file() or file.suffix.lower() not in SUFFIXES:
        raise ValueError("Choose .safetensors, .pth or .pt weights.")
    result = selection(file)
    remember_media_directory(kind, file.parent, order)
    return {"path": result}


def media_directories():
    try:
        data = json.loads(MEDIA_DIRS.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError, RecursionError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {key: data[key] for key in ("image", "audio", "video", *DEPTH_PICKERS)
            if isinstance(data.get(key), str) and data[key] and "\0" not in data[key]}


def media_start(kind, default):
    try:
        saved = media_directories().get(kind)
    except OSError:
        return default
    if saved:
        directory = Path(saved)
        try:
            if directory.is_absolute() and directory.is_dir():
                return directory
        except (OSError, ValueError):
            pass
    return default


def remember_media_directory(kind, directory, order):
    # Keep local preferences independent of workflow files and model settings.
    with MEDIA_DIRS_LOCK:
        # A slow copy must not undo a later successful choice, even of the same folder.
        if order <= MEDIA_LAST_SUCCESS.get(kind, 0):
            return
        MEDIA_LAST_SUCCESS[kind] = order
        try:
            # A transient read error must never turn into a write of an empty history.
            paths = media_directories()
            if paths.get(kind) == str(directory):
                return
            paths[kind] = str(directory)
            MEDIA_DIRS.parent.mkdir(parents=True, exist_ok=True)
            temp = None
            try:
                with NamedTemporaryFile(dir=MEDIA_DIRS.parent, delete=False) as file:
                    temp = Path(file.name)
                    file.write(json.dumps(paths).encode("utf-8"))
                temp.replace(MEDIA_DIRS)
            finally:
                if temp is not None:
                    temp.unlink(missing_ok=True)
        except OSError as exc:
            log.warning("Could not save the last %s folder · %s", kind, exc)


def pick_directory(initial, title, mode="directory"):
    return run_picker(initial, title, mode)[0]


def run_picker(initial, title, mode, extensions=()):
    if not PICKER_LOCK.acquire(blocking=False):
        raise ValueError("A file picker is already open.")
    try:
        command = [sys.executable, str(APP_ROOT / "pick_directory.py"), str(initial), title, mode]
        if extensions:
            command.append(" ".join("*" + ext for ext in extensions))
        result = subprocess.run(command, capture_output=True, text=True,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if result.returncode:
            raise ValueError("The native picker is unavailable.")
        # Assign the order while the dialog lock is still held. File I/O stays outside.
        return json.loads(result.stdout), next(MEDIA_SELECTIONS)
    finally:
        PICKER_LOCK.release()


def pick_media(kind, video_filter=None):
    extensions = AUDIO_EXTENSIONS if kind == "audio" else ()
    if kind == "video":
        extensions = VIDEO_EXTENSIONS
        if video_filter is not None:
            requested = {ext.strip().lower() for ext in video_filter.split(",")}
            if not requested.issubset(VIDEO_EXTENSIONS):
                raise ValueError("Invalid video format filter.")
            extensions = tuple(ext for ext in VIDEO_EXTENSIONS if ext in requested)
    selected, order = run_picker(media_start(kind, Path.home()), "Open " + kind.title(), kind, extensions)
    if not selected:
        return {}
    path = Path(selected)
    if not path.is_file():
        raise ValueError("Choose an existing file.")
    if kind == "image":
        with path.open("rb") as source:
            raw = source.read(MAX_IMAGE_UPLOAD + 1)
        if not 0 < len(raw) <= MAX_IMAGE_UPLOAD:
            raise ValueError("Image uploads are limited to 160 MiB.")
        result = {**store_asset(raw), "directory": str(path.parent)}
    else:
        audio = kind == "audio"
        if path.suffix.lower() not in extensions:
            raise ValueError(f"Choose a supported {kind} file.")
        with path.open("rb") as source:
            length = os.fstat(source.fileno()).st_size
            if not 0 < length <= (MAX_AUDIO_UPLOAD if audio else MAX_UPLOAD):
                raise ValueError("Audio uploads are limited to 256 MB." if audio else "File size is limited to 32 MB.")
            result = {"key": save_upload_stream(source, length, path.name)}
    remember_media_directory(kind, path.parent, order)
    return {**result, "label": path.name}
