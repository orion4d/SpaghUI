"""Full-resolution previews owned by a workflow and node."""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock
from uuid import uuid4

from PIL import Image, ImageOps, PngImagePlugin

from app_paths import PROJECT_ROOT
from color_models import display_image
from imaging import MAX_IMAGE_PIXELS


ROOT = PROJECT_ROOT / "cache" / "previews"
KEY = re.compile(r"[a-f0-9]{32,64}")
NODE_PATH = r"(?:[a-zA-Z0-9_-]{1,48}/){0,8}[a-zA-Z0-9_-]{1,48}"
ROUTE = re.compile(rf"/api/previews/([a-f0-9]{{32,64}})/({NODE_PATH})/(image|thumbnail|tile|mask|mask-thumbnail|clear|paste)")
LOCK = RLock()


@dataclass(frozen=True)
class BatchPreview:
    first: Image.Image | None
    length: int
    revision: str | None = None


def namespace(workflow):
    key = workflow.get("cacheId")
    if isinstance(key, str) and KEY.fullmatch(key):
        return key
    ids = [node["id"] for node in workflow["nodes"]]
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def _directory(key, node):
    return ROOT.joinpath(key, *node.split("/"))


def _write(path, image, metadata=None):
    with NamedTemporaryFile(dir=path.parent, suffix=".png", delete=False) as temporary:
        staged = Path(temporary.name)
    try:
        image.save(staged, format="PNG", pnginfo=metadata, compress_level=3)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def _batch(directory):
    try:
        data = json.loads((directory / "batch.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return None
    if (isinstance(data, dict) and isinstance(data.get("revision"), str)
            and re.fullmatch(r"[a-f0-9]{32}", data["revision"])
            and type(data.get("length")) is int and data["length"] > 0):
        return data
    return None


def _batch_directory(directory, data):
    return directory / ("batch-" + data["revision"])


def _delete_frames(frames):
    if frames.is_dir():
        for file in frames.glob("*.png"):
            file.unlink(missing_ok=True)
        frames.rmdir()


def _clear_batch(directory):
    previous = _batch(directory)
    (directory / "batch.json").unlink(missing_ok=True)
    if previous:
        _delete_frames(_batch_directory(directory, previous))


def _metadata(revision, workflow):
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("preview_revision", revision)
    if workflow is not None:
        metadata.add_text("workflow", json.dumps(workflow, ensure_ascii=False), zip=True)
    return metadata


def save(key, node, image, mask=None, workflow=None):
    with LOCK:
        directory = _directory(key, node)
        directory.mkdir(parents=True, exist_ok=True)
        revision = uuid4().hex
        normalized = display_image(image)
        _write(directory / "image.png", normalized, _metadata(revision, workflow))
        mask_path = directory / "mask.png"
        if mask is None:
            mask_path.unlink(missing_ok=True)
        else:
            mask_metadata = PngImagePlugin.PngInfo()
            mask_metadata.add_text("preview_revision", revision)
            _write(mask_path, mask.convert("L"), mask_metadata)
        _clear_batch(directory)


class BatchWriter:
    """Publish completed frames while keeping just one full image in memory."""

    def __init__(self, key, node, total):
        self.directory = _directory(key, node)
        self.revision = uuid4().hex
        self.total = total
        self.length = 0
        self.frames = _batch_directory(self.directory, {"revision": self.revision})

    def append(self, image, workflow):
        if not isinstance(image, Image.Image):
            raise ValueError("Preview Image needs a batch of images.")
        if image.width * image.height > MAX_IMAGE_PIXELS:
            raise ValueError("Output exceeds 40.96 megapixels.")
        normalized = display_image(image)
        metadata = _metadata(self.revision, workflow)
        with LOCK:
            self.frames.mkdir(parents=True, exist_ok=True)
            _write(self.frames / f"{self.length}.png", normalized, metadata)
            tile = ImageOps.contain(normalized, (224, 224), Image.Resampling.LANCZOS)
            _write(self.frames / f"tile-{self.length}.png", tile)
            previous = _batch(self.directory)
            batch = {"revision": self.revision, "length": self.length + 1, "total": self.total}
            with NamedTemporaryFile(dir=self.directory, delete=False) as temporary:
                staged = Path(temporary.name)
                temporary.write(json.dumps(batch).encode())
            try:
                staged.replace(self.directory / "batch.json")
            finally:
                staged.unlink(missing_ok=True)
            self.length += 1
            if previous and previous["revision"] != self.revision:
                _delete_frames(_batch_directory(self.directory, previous))
            for name in ("image.png", "mask.png"):
                (self.directory / name).unlink(missing_ok=True)
        return BatchPreview(image, self.length, self.revision)


def save_batch(key, node, images, length, workflow, checkpoint):
    if not length:
        clear(key, node)
        return BatchPreview(None, 0)
    directory = _directory(key, node)
    revision = uuid4().hex
    batch = {"revision": revision, "length": length}
    frames = _batch_directory(directory, batch)
    metadata = _metadata(revision, workflow)
    first = None
    if length > 1:
        with LOCK:
            frames.mkdir(parents=True)
    published = False
    try:
        for index, image in enumerate(images):
            checkpoint()
            if not isinstance(image, Image.Image):
                raise ValueError("Preview Image needs a batch of images.")
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise ValueError("Output exceeds 40.96 megapixels.")
            if index == 0:
                first = image
            if length == 1:
                save(key, node, image, workflow=workflow)
            else:
                normalized = display_image(image)
                _write(frames / f"{index}.png", normalized, metadata)
                tile = (ImageOps.contain(normalized, (224, 224), Image.Resampling.LANCZOS)
                        if max(normalized.size) > 224 else normalized)
                _write(frames / f"tile-{index}.png", tile)
        if length == 1:
            return BatchPreview(first, length)
        checkpoint()
        with LOCK:
            previous = _batch(directory)
            with NamedTemporaryFile(dir=directory, delete=False) as temporary:
                staged = Path(temporary.name)
                temporary.write(json.dumps(batch).encode())
            try:
                staged.replace(directory / "batch.json")
                published = True
            finally:
                staged.unlink(missing_ok=True)
            if previous:
                _delete_frames(_batch_directory(directory, previous))
            for name in ("image.png", "mask.png"):
                (directory / name).unlink(missing_ok=True)
        return BatchPreview(first, length, revision)
    finally:
        if length > 1 and not published:
            _delete_frames(frames)


def _open(path):
    with Image.open(path, formats=("PNG",)) as image:
        return image.copy()


def load(key, node):
    with LOCK:
        directory = _directory(key, node)
        batch = _batch(directory)
        if batch:
            return _open(_batch_directory(directory, batch) / "0.png"), None
        image = _open(directory / "image.png")
        mask_path = directory / "mask.png"
        mask = _open(mask_path) if mask_path.is_file() else None
        if mask is not None and mask.info.get("preview_revision") != image.info.get("preview_revision"):
            mask = None
        return image, mask


def original(key, node, index=0, revision=None, *, tile=False):
    with LOCK:
        directory = _directory(key, node)
        batch = _batch(directory)
        if batch:
            if index == -1:
                index = batch["length"] - 1
            if not 0 <= index < batch["length"] or (revision is not None and revision != batch["revision"]):
                raise FileNotFoundError("Preview frame not found.")
            name = f"tile-{index}.png" if tile else f"{index}.png"
            return (_batch_directory(directory, batch) / name).read_bytes(), {
                "X-Series-Length": str(batch["length"]), "X-Preview-Revision": batch["revision"],
                "X-Series-Total": str(batch.get("total", batch["length"])), "X-Preview-Index": str(index),
            }
        if index not in (0, -1) or revision is not None or tile:
            raise FileNotFoundError("Preview frame not found.")
        return (directory / "image.png").read_bytes(), {}


def clear(key, node):
    with LOCK:
        directory = _directory(key, node)
        _clear_batch(directory)
        for name in ("image.png", "mask.png"):
            (directory / name).unlink(missing_ok=True)
        while directory != ROOT:
            try:
                directory.rmdir()
            except OSError:
                break
            directory = directory.parent
