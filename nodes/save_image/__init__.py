from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

from color_models import display_image
from imaging import MAX_IMAGE_PIXELS, workflow_metadata
from media_files import SAFE_NAME, embedded_workflow, publish_image, publishing_directory, subfolder
from nodes import Node, NumberField


FORMATS = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp", "TIFF": ".tif"}
NAMING_MODES = (("random", "Random suffix"), ("increment", "Incrementing number"), ("timestamp", "Date and time"))


def settings(params, filename=None):
    if filename is None:
        filename = params.get("filename", "orion4d")
    prefix = params.get("prefix", "")
    format_name = params.get("format", "PNG")
    if not isinstance(filename, str) or len(filename) > 80 or not SAFE_NAME.fullmatch(filename):
        raise ValueError("The filename must contain 1 to 80 valid filename characters.")
    filename = filename.strip(" .")
    if not filename or not isinstance(format_name, str) or format_name not in FORMATS:
        raise ValueError("Check the image filename and format.")
    suffix = Path(filename).suffix.lower()
    if suffix in {*FORMATS.values(), ".jpeg", ".tiff"}:
        filename = filename[:-len(suffix)]
    if not isinstance(prefix, str) or len(prefix) > 80 or (prefix and not SAFE_NAME.fullmatch(prefix)):
        raise ValueError("The prefix may contain up to 80 valid filename characters.")
    prefix = prefix.strip(" .")
    if prefix:
        filename = f"{prefix}_{filename}"
    naming = params.get("naming", "random")
    if not any(naming == mode for mode, _ in NAMING_MODES):
        raise ValueError("Invalid image naming mode.")
    return filename, format_name, round(NODE.number(params, "quality")), naming


def output_subfolder(params, value=None):
    value = params.get("subfolder", "") if value is None else value
    if not isinstance(value, str) or len(value) > 512:
        raise ValueError("Subfolder must contain at most 512 characters.")
    return subfolder(value.strip())


def process(params, image, filename=None, subfolder=None):
    folder = output_subfolder(params, subfolder)
    if (directory := publishing_directory()) is not None:
        if image.width * image.height > MAX_IMAGE_PIXELS:
            raise ValueError("Output exceeds 40 megapixels.")
        save(directory, params, image, filename=filename, folder=folder)
    else:
        settings(params, filename)
    return image


def save(directory, params, image, *, filename=None, folder=None):
    filename, format_name, quality, naming = settings(params, filename)
    root = directory
    directory = directory / output_subfolder(params, folder)
    if naming == "timestamp":
        filename += "_" + datetime.now().strftime("%d_%m_%Y_%H-%M_%S")
    directory.mkdir(parents=True, exist_ok=True)
    native_cmyk = image.mode == "CMYK" and format_name in {"JPEG", "TIFF"}
    if not native_cmyk:
        image = display_image(image)
    if format_name == "JPEG" and image.mode not in {"RGB", "L", "CMYK"}:
        image = image.convert("RGB")

    with NamedTemporaryFile(dir=directory, delete=False) as temporary:
        pending = Path(temporary.name)
    try:
        workflow = embedded_workflow()
        metadata = workflow_metadata(workflow() if workflow else None, format_name)
        if native_cmyk:
            image.save(pending, format=format_name, quality=quality, icc_profile=image.info.get("icc_profile"), **metadata)
        else:
            image.save(pending, format=format_name, quality=quality, **metadata)
        numbered = None if naming == "random" else naming == "increment"
        path = publish_image(pending, directory, filename, FORMATS[format_name], numbered=numbered)
    finally:
        pending.unlink(missing_ok=True)
    return path.relative_to(root).as_posix()


NODE = Node("Sauvegarder l’image", "▣", "Entrées et sorties", process, terminal=True, editor="save",
            ports=(("image", "Image"), ("filename", "Filename"), ("subfolder", "Subfolder")),
            port_types={"filename": "text", "subfolder": "text"}, optional_ports=frozenset({"filename", "subfolder"}),
            preserve_mode=True, preserve_color_model=True, fields={
                "prefix": {"kind": "text", "label": "Prefix", "default": "", "maximumLength": 80},
                "filename": {"kind": "text", "label": "Nom du fichier", "default": "orion4d", "maximumLength": 80},
                "subfolder": {"kind": "text", "label": "Subfolder", "default": "", "maximumLength": 512},
                "naming": {"kind": "select", "label": "Naming", "default": "random", "options": NAMING_MODES},
                "format": {"kind": "select", "label": "Format", "default": "PNG",
                           "options": [[kind, "WebP" if kind == "WEBP" else kind] for kind in FORMATS]},
                "quality": NumberField("Qualité JPEG / WebP", 92, 1, 100),
            })
