"""Read image files selected by a directory node or a folder picker."""

from pathlib import Path

from PIL import Image

from color_models import display_image
from imaging import read_image
from media_files import ROOT, local_directory
from raster import size_ok
from utility_fields import slot, text


DIRECTORY_FIELDS = (slot("directory", "Directory", "directory", optional=True),
                    text("path", "Folder path", socket=False, maximum=4096))
EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff", ".avif", ".tga"}


def image_directory(directory, path):
    if directory is None:
        if not path.strip():
            raise ValueError("Choose a folder containing images.")
        directory = Path(path.strip().strip('"')).expanduser()
    folder = local_directory(ROOT / directory)
    if not folder.is_dir():
        raise ValueError(f"Image folder not found · {folder}")
    return folder


def is_image_file(file):
    return file.suffix.lower() in EXTENSIONS and file.is_file()


def image_files(directory, path, pattern="*"):
    folder = image_directory(directory, path)
    pattern = pattern.strip()
    glob = Path(pattern)
    if not pattern or glob.anchor or ".." in glob.parts:
        raise ValueError("Enter a glob pattern within the selected folder, such as *.png.")
    files = sorted((file for file in folder.glob(pattern) if is_image_file(file)),
                   key=lambda file: (file.name.casefold(), str(file).casefold(), str(file)))
    if not files:
        raise ValueError(f"No images match {pattern} in {folder}.")
    return files


def open_image(file):
    try:
        return display_image(read_image(file))
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Could not open {file.name} · {exc}") from exc


def image_size(file):
    try:
        with Image.open(file) as source:
            width, height = size_ok(*source.size)
            return (height, width) if source.getexif().get(274, 1) in (5, 6, 7, 8) else (width, height)
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Could not open {file.name} · {exc}") from exc
