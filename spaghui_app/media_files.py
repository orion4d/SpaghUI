"""Local media uploads and staged exports."""

import base64
import hashlib
import io
import lzma
import os
import re
import zlib
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from uuid import uuid4

from app_paths import PROJECT_ROOT


ROOT = PROJECT_ROOT
UPLOADS = ROOT / "data" / "files"
MAX_UPLOAD = 32 * 1024 * 1024
UPLOAD_ID = re.compile(r"[a-f0-9]{64}(?:\.[a-z0-9]{1,10})?")
SAFE_NAME = re.compile(r"[\w .()@+-]{1,120}")
RESERVED = re.compile(r"(?:CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])(?:\..*)?", re.I)
ACTIVE = ContextVar("media_exports", default=None)
EXPORT_OPTIONS = ContextVar("media_export_options", default=(None, None, None, None))


def component(value):
    if not SAFE_NAME.fullmatch(value) or value != value.strip(" .") or RESERVED.fullmatch(value):
        raise ValueError("Invalid filename or subfolder name.")
    return value


def subfolder(value):
    return "/".join(component(part) for part in value.replace("\\", "/").split("/")) if value else ""


def save_upload(data, name):
    return save_upload_stream(io.BytesIO(data), len(data), name)


def save_upload_stream(source, length, name):
    suffix = Path(name).suffix.lower()
    if not re.fullmatch(r"\.[a-z0-9]{1,10}", suffix):
        suffix = ""
    UPLOADS.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    temporary = None
    try:
        with NamedTemporaryFile(dir=UPLOADS, delete=False) as file:
            temporary = Path(file.name)
            remaining = length
            while remaining:
                chunk = source.read(min(remaining, 1024 * 1024))
                if not chunk:
                    raise ValueError("The upload was incomplete.")
                file.write(chunk)
                digest.update(chunk)
                remaining -= len(chunk)
        key = digest.hexdigest() + suffix
        destination = UPLOADS / key
        if not destination.is_file():
            temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return key


def upload_path(key):
    if not isinstance(key, str) or not UPLOAD_ID.fullmatch(key):
        raise ValueError("Select a file to import.")
    path = (UPLOADS / key).resolve()
    if path.parent != UPLOADS.resolve() or not path.is_file():
        raise ValueError("The imported file could not be found.")
    return path


def read_file(value):
    if UPLOAD_ID.fullmatch(value):
        return str(upload_path(value))
    stage = ACTIVE.get()
    if stage is not None:
        folder = stage.resolve()
        candidate = (folder / value).resolve()
        if candidate.is_relative_to(folder) and (candidate.is_file() or candidate.is_dir()):
            return str(candidate)
    raise ValueError("Import a file or connect a path to a file exported during this run.")


def video_frames(filename):
    import cv2

    path = Path(filename)
    with path.open("rb") as stream:
        header = stream.read(16)
    if not (header[:4] == b"RIFF" and header[8:12] == b"AVI "
            or header[4:8] == b"ftyp" or header.startswith(b"\x1aE\xdf\xa3")):
        raise ValueError("Expected an AVI, MP4, MOV, MKV, or WebM video.")
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        if not capture.isOpened():
            raise ValueError("Could not open the video.")
        for _ in range(10_000):
            ready, frame = capture.read()
            if not ready:
                break
            if frame.shape[0] * frame.shape[1] > 24_000_000:
                raise ValueError("A video frame exceeds 24 megapixels.")
            yield frame
        else:
            raise ValueError("The video exceeds 10,000 frames.")
    finally:
        capture.release()


def decode_base64(text, *, limit=MAX_UPLOAD):
    if text.startswith("data:") and "," in text:
        text = text.split(",", 1)[1]
    compact = "".join(text.split())
    if len(compact) > (limit + 2) // 3 * 4:
        raise ValueError("The Base64 data exceeds the size limit.")
    decoded = base64.b64decode(compact, validate=True)
    if len(decoded) > limit:
        raise ValueError("The decoded data exceeds the size limit.")
    return decoded


def decompress(data, method):
    if method == "lzma":
        unpacker = lzma.LZMADecompressor(memlimit=128 * 1024 * 1024)
        result = unpacker.decompress(data, max_length=MAX_UPLOAD + 1)
    else:
        unpacker = zlib.decompressobj(wbits=31 if method == "gzip" else zlib.MAX_WBITS)
        result = unpacker.decompress(data, MAX_UPLOAD + 1)
    if len(result) > MAX_UPLOAD or not unpacker.eof:
        raise ValueError("The archive is incomplete or exceeds 32 MB when decompressed.")
    return result


@contextmanager
def exports(directory, *, destination=None, replace=None, workflow=None, image_names=None):
    token = ACTIVE.set(directory)
    options = EXPORT_OPTIONS.set((destination, replace, workflow, image_names))
    try:
        yield
    finally:
        EXPORT_OPTIONS.reset(options)
        ACTIVE.reset(token)


@contextmanager
def temporary_exports():
    if ACTIVE.get() is not None:
        yield
        return
    temporary = ROOT / "tmp"
    temporary.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="orion-media-", dir=temporary) as folder, exports(Path(folder)):
        yield


def get_output_directory():
    directory = ACTIVE.get()
    if directory is None:
        raise RuntimeError("No active output directory.")
    return str(directory)


def publishing_directory():
    return ACTIVE.get() if EXPORT_OPTIONS.get()[0] is not None else None


def stage_export_folder(folder):
    relative = Path(subfolder(folder))
    staging = Path(get_output_directory()) / relative
    destination = EXPORT_OPTIONS.get()[0]
    staging.mkdir(parents=True, exist_ok=False)
    return staging, destination / relative if destination is not None else staging


def local_directory(path):
    staging = ACTIVE.get()
    destination = EXPORT_OPTIONS.get()[0]
    if staging is not None and destination is not None and path.is_relative_to(destination):
        pending = staging / path.relative_to(destination)
        if pending.is_dir():
            return pending
    return path


def named_export(folder, prefix, extension, padding, overwrite, *, companions=()):
    stage = Path(get_output_directory())
    destination, replace, _, _ = EXPORT_OPTIONS.get()
    parent = Path(subfolder(folder))
    prefix = component(prefix)
    relative = parent / (prefix + extension)
    if overwrite:
        if replace is not None:
            replace.add(relative)
            replace.update(relative.with_suffix(suffix) for suffix in companions)
    else:
        for counter in range(1, 1_000_001):
            stem = f"{prefix}_{counter:0{padding}d}"
            relative = parent / (stem + extension)
            candidates = (relative, *(relative.with_suffix(suffix) for suffix in companions))
            if not any((stage / path).exists() or (destination and (destination / path).exists())
                       for path in candidates):
                break
        else:
            raise ValueError("No export number is available.")
    path = stage / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    return path, relative.as_posix()


def embedded_workflow():
    return EXPORT_OPTIONS.get()[2]


def get_input_directory():
    return str(UPLOADS)


def get_save_image_path(prefix, directory, width, height):
    relative = Path(subfolder(prefix))
    folder = Path(directory) / relative.parent
    folder.mkdir(parents=True, exist_ok=True)
    counter = 1
    while any(folder.glob(f"{relative.name}_{counter:05}.*")):
        counter += 1
    return str(folder), relative.name, counter, str(relative.parent), prefix


def next_image_path(directory, stem, extension, numbered, *, other=None):
    locations = (directory, other) if other is not None else (directory,)
    filename = stem + extension
    if not numbered:
        candidates = (folder / filename for folder in locations)
        if not any(path.exists() or path.is_symlink() for path in candidates):
            return directory / filename
    pattern = re.compile(rf"{re.escape(stem)}_([0-9]{{6,}})\.[^.]+", re.IGNORECASE if os.name == "nt" else 0)
    counter = 0
    for folder in locations:
        if folder.is_dir():
            for path in folder.iterdir():
                if match := pattern.fullmatch(path.name):
                    counter = max(counter, int(match[1]))
    return directory / f"{stem}_{counter + 1:06d}{extension}"


def publish_new(entry, destination, next_path):
    """Move the staged file into place without replacing an existing file."""
    while True:
        try:
            if os.name == "nt":
                entry.rename(destination)
            else:
                os.link(entry, destination)
                entry.unlink()
            return destination
        except FileExistsError:
            destination = next_path()


def publish_image(entry, directory, stem, extension, *, numbered=None):
    output, _, _, image_names = EXPORT_OPTIONS.get()
    if output is not None:
        output = output / directory.relative_to(ACTIVE.get())
    if numbered is None:
        def candidate():
            return directory / f"{stem}-{uuid4().hex[:10]}{extension}"
    else:
        def candidate():
            return next_image_path(directory, stem, extension, numbered, other=output)
    path = publish_new(entry, candidate(), candidate)
    if numbered is not None and image_names is not None:
        image_names[path.relative_to(ACTIVE.get())] = (stem, extension, numbered)
    return path


def commit(staging, directory, replace=(), *, image_names=None):
    image_names = image_names or {}
    staged = {path.relative_to(staging) for path in staging.rglob("*") if path.is_file()}
    # Keep the order in which Save Image produced numbered files.
    entries = [*sorted(staged.difference(image_names)), *(path for path in image_names if path in staged)]
    names = {}
    for relative in entries:
        entry = staging / relative
        destination = directory / relative
        if destination.parent.resolve() != directory.resolve() / relative.parent:
            raise ValueError("The export directory cannot be a symbolic link.")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if relative in image_names:
            def candidate():
                return next_image_path(destination.parent, *image_names[relative])
            destination = publish_new(entry, candidate(), candidate)
        elif relative in replace:
            entry.replace(destination)
        else:
            destination = publish_new(entry, destination, lambda: destination.with_name(
                f"{entry.stem}-{uuid4().hex[:10]}{entry.suffix}"))
        names[relative.as_posix()] = destination.relative_to(directory).as_posix()
    return names
