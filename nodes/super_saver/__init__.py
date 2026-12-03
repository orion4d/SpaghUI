import re
from datetime import datetime

import numpy as np
from PIL import Image, ImageOps, PngImagePlugin

from color_models import display_image
from imaging import workflow_metadata
from media_files import embedded_workflow, named_export
from nodes.save_image import FORMATS
from utility_fields import choice, flag, number, slot, text, utility


def save(image_on, image, caption, log, metadata, format, image_folder, image_prefix, jpeg, webp, compression,
         strip, text_on, text_folder, text_prefix, extension, timestamp, padding, overwrite, *alphas):
    paths = ["", ""]
    now = datetime.now()
    stamp = {"none": "", "date": now.strftime("_%Y-%m-%d_%H-%M-%S"),
             "time": now.strftime("_%H%M%S"), "unix": f"_{int(now.timestamp())}"}[timestamp]
    if image_on and image is not None:
        caption = caption.strip()
        path, paths[0] = named_export(image_folder, image_prefix + stamp, FORMATS[format],
                                      padding, overwrite, companions=(".txt",) if caption else ())
        workflow = embedded_workflow()
        options = workflow_metadata(workflow() if workflow and not strip else None, format)
        if format == "PNG":
            png = options.get("pnginfo", PngImagePlugin.PngInfo())
            if log.strip():
                png.add_itxt("description", log.strip())
            if metadata.strip():
                png.add_itxt("metadata", metadata.strip())
            display_image(image).save(path, format, pnginfo=png, compress_level=4)
        elif format == "JPEG":
            native = image if image.mode == "CMYK" else display_image(image).convert("RGB")
            native.save(path, format, quality=jpeg, icc_profile=native.info.get("icc_profile"), **options)
        elif format == "WEBP":
            display_image(image).save(path, format, quality=webp, method=6, **options)
        else:
            save_tiff(path, image, compression, [alpha for alpha in alphas if alpha is not None], options)
        if caption:
            path.with_suffix(".txt").write_text(caption, encoding="utf-8")
    if text_on and log.strip():
        ext = extension.strip().lstrip(".")
        if not re.fullmatch(r"[a-zA-Z0-9]{1,12}", ext):
            raise ValueError("Invalid text file extension.")
        path, paths[1] = named_export(text_folder, text_prefix + stamp, "." + ext, padding, overwrite)
        path.write_text(log, encoding="utf-8")
    return tuple(paths)


def save_tiff(path, image, compression, masks, options):
    if not masks:
        image.save(path, "TIFF", compression={"none": "raw", "lzw": "tiff_lzw", "deflate": "tiff_adobe_deflate"}[compression],
                   icc_profile=image.info.get("icc_profile"), **options)
        return
    rgba = display_image(image).convert("RGBA")
    channels = [ImageOps.grayscale(mask).resize(image.size, Image.Resampling.BILINEAR) for mask in masks]
    if len(channels) == 1:
        rgba.putalpha(channels[0])
        save_tiff(path, rgba, compression, [], options)
        return
    try:
        from tifffile import imwrite
    except ImportError as exc:
        raise ValueError("Exporting TIFF with multiple masks requires tifffile.") from exc
    pixels = np.dstack([np.asarray(rgba.convert("RGB")), *(np.asarray(mask) for mask in channels)])
    imwrite(path, pixels, photometric="rgb", planarconfig="contig",
            extrasamples=("unassalpha", *((len(channels) - 1) * ("unspecified",))),
            compression=None if compression == "none" else compression, description=options.get("tiffinfo", {}).get(270))


NODE = utility("Super Saver", None, save, (
    flag("image_enable", "Exporter l’image", True), slot("image", "Image", "image", optional=True),
    text("caption_image", "Légende image", multiline=True),
    text("txt", "Texte à enregistrer", multiline=True), text("metadata", "Métadonnées PNG", multiline=True),
    choice("image_format", "Format image", "PNG", ((key, key) for key in FORMATS)),
    text("image_folder", "Dossier image", "Images", maximum=240), text("image_prefix", "Préfixe image", "img", maximum=95),
    number("jpeg_quality", "Qualité JPEG", 95, minimum=1, maximum=100, step=1),
    number("webp_quality", "Qualité WebP", 90, minimum=1, maximum=100, step=1),
    choice("compression", "Compression TIFF", "deflate", (("deflate", "Deflate"), ("lzw", "LZW"), ("none", "Aucune"))),
    flag("strip_workflow", "Retirer le workflow du PNG"), flag("text_enable", "Exporter le texte", True),
    text("text_folder", "Dossier texte", "Text", maximum=240), text("text_prefix", "Préfixe texte", "text", maximum=95),
    text("extension", "Extension texte", "txt", maximum=12),
    choice("timestamp", "Horodatage", "none", (("none", "Aucun"), ("date", "Date et heure"),
                                              ("time", "Heure"), ("unix", "Horodatage Unix"))),
    number("padding", "Chiffres du compteur", 4, minimum=1, maximum=8, step=1),
    flag("overwrite", "Écraser le fichier"),
    *(slot(f"alpha_{i}", f"Masque TIFF {i}", "image", optional=True) for i in range(1, 9)),
), (("out", "Chemin image", "text"), ("out_text", "Chemin texte", "text")),
    category="FileIO", icon="▣", editor="super-saver", volatile=True, run_target=True,
    description="Exporte une image, sa légende et un texte, avec métadonnées PNG et numérotation.")
