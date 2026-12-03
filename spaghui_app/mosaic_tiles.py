"""Tile slicing, placement, blending and staged export."""

from math import ceil
from uuid import uuid4

import numpy as np
from PIL import Image, ImageChops, ImageColor

from graph_values import Series
from image_folders import open_image
from imaging import workflow_metadata
from media_files import component, embedded_workflow, named_export, stage_export_folder, subfolder
from raster import resized, size_ok
from utility_fields import choice, number, text


ORDERS = (("row_major", "Rows"), ("column_major", "Columns"), ("snake_row", "Snake rows"), ("snake_col", "Snake columns"))
BLENDS = (("last", "Last tile"), ("average", "Average"), ("alpha_over", "Alpha over"), ("add", "Add"),
          ("multiply", "Multiply"), ("screen", "Screen"), ("lighten", "Lighten"), ("darken", "Darken"),
          ("max", "Maximum"), ("min", "Minimum"), ("weighted", "Weighted"),
          ("feather_linear", "Linear feather"), ("feather_cosine", "Cosine feather"))
PLACEMENT = (
    number("offset_x", "Offset X", 0, minimum=-10000, maximum=10000, step=1),
    number("offset_y", "Offset Y", 0, minimum=-10000, maximum=10000, step=1),
    number("gutter", "Gutter", 0, minimum=-4096, maximum=4096, step=1),
    number("overlap_x", "Overlap X", 0, minimum=0, maximum=4096, step=1),
    number("overlap_y", "Overlap Y", 0, minimum=0, maximum=4096, step=1),
    choice("overlap_blend", "Blend mode", "last", BLENDS),
    number("blend_weight", "Blend weight", .5, minimum=0, maximum=1, step=.01),
    number("feather_px", "Feather width (px)", 0, minimum=0, maximum=2048, step=1),
    text("bg_color", "Background color", "#000000", maximum=32, accepts_number=False),
    number("bg_alpha", "Background alpha", 0, minimum=0, maximum=255, step=1),
)
ASSEMBLY_OUTPUTS = (("out", "Image", "image"), ("out_path", "Save path", "text"))


def grid_fields(limit=512):
    return (number("rows", "Rows", 2, minimum=1, maximum=limit, step=1),
            number("cols", "Columns", 2, minimum=1, maximum=limit, step=1))


def export_fields(prefix):
    return (choice("filetype", "Format", "png", (("png", "PNG"), ("jpg", "JPEG"))),
            number("quality", "JPEG quality", 95, minimum=1, maximum=100, step=1),
            text("basename", "Filename prefix", prefix, maximum=80),
            text("subfolder", "Export subfolder", maximum=240))


def image_metadata(filetype):
    workflow = embedded_workflow()
    return workflow_metadata(workflow() if workflow else None, "PNG" if filetype == "png" else "JPEG")


def save_image(image, path, filetype, quality, metadata):
    if filetype == "png":
        image.save(path, format="PNG", compress_level=3, **metadata)
    else:
        image.convert("RGB").save(path, format="JPEG", quality=quality, **metadata)


def exports_root(folder):
    part = subfolder(folder)
    return f"tiles/{part}" if part else "tiles"


def tile_image(image, rows, cols, fit, filetype, quality, basename, folder, *, checkpoint):
    if not isinstance(image, Image.Image):
        raise ValueError("Connect a single image to tile.")
    if image.mode == "P":
        image = image.convert("RGBA" if "transparency" in image.info else "RGB")
    width = image.width // cols if fit == "crop" else ceil(image.width / cols)
    height = image.height // rows if fit == "crop" else ceil(image.height / rows)
    if not width or not height:
        raise ValueError("Use fewer rows or columns, or switch Fit to Pad.")
    used = size_ok(width * cols, height * rows)
    base = image
    if fit == "pad" and image.size != used:
        base = Image.new(image.mode, used)
        base.paste(image)

    def tile(index):
        row, col = divmod(index, cols)
        left, top = col * width, row * height
        return base.crop((left, top, left + width, top + height))

    prefix = component(basename)
    group = f"{prefix}_{rows}x{cols}_{uuid4().hex[:10]}"
    staging, output = stage_export_folder(f"{exports_root(folder)}/{group}")
    metadata = image_metadata(filetype)
    for index in range(rows * cols):
        checkpoint()
        row, col = divmod(index, cols)
        save_image(tile(index), staging / f"{prefix}_r{row:02d}_c{col:02d}.{filetype}", filetype, quality, metadata)
    return Series(rows * cols, tile), output


def cell(index, rows, cols, order):
    if order in {"column_major", "snake_col"}:
        col, row = divmod(index, rows)
        return (rows - 1 - row if order == "snake_col" and col % 2 else row), col
    row, col = divmod(index, cols)
    return row, (cols - 1 - col if order == "snake_row" and row % 2 else col)


def feather(size, source, horizontal, vertical, cosine):
    def axis(length, start, end, radius):
        if radius == 0:
            return np.ones(end - start, dtype=np.float32)
        positions = np.arange(start, end, dtype=np.float32)
        distance = np.minimum(positions + .5, length - positions - .5)
        profile = np.minimum(distance / min(radius, length / 2), 1)
        return (1 - np.cos(profile * np.pi)) / 2 if cosine else profile

    wx = axis(size[0], source[0], source[2], horizontal)
    wy = axis(size[1], source[1], source[3], vertical)
    return Image.fromarray(np.rint(wy[:, None] * wx * 255).astype(np.uint8))


PIXEL_BLENDS = {"add": ImageChops.add, "multiply": ImageChops.multiply, "screen": ImageChops.screen,
                "lighten": ImageChops.lighter, "max": ImageChops.lighter,
                "darken": ImageChops.darker, "min": ImageChops.darker}


def paste_tile(canvas, covered, tile, x, y, mode, weight, feather_x, feather_y):
    box = max(0, x), max(0, y), min(canvas.width, x + tile.width), min(canvas.height, y + tile.height)
    left, top, right, bottom = box
    if left >= right or top >= bottom:
        return
    source = left - x, top - y, right - x, bottom - y
    size = tile.size
    tile = tile.convert("RGBA").crop(source)
    if mode == "alpha_over":
        canvas.alpha_composite(tile, (left, top))
        return
    if covered is not None:
        overlap = covered.crop(box)
        if overlap.getbbox():
            under = canvas.crop(box)
            if mode.startswith("feather_"):
                mask = feather(size, source, feather_x, feather_y, mode == "feather_cosine")
                blend = Image.composite(tile, under, mask)
            elif mode in {"average", "weighted"}:
                blend = Image.blend(under, tile, weight if mode == "weighted" else .5)
            else:
                blend = PIXEL_BLENDS[mode](under, tile)
            tile = Image.composite(blend, tile, overlap)
        covered.paste(255, box)
    canvas.paste(tile, (left, top))


def assemble(placements, rows, cols, tile_size, tile_extents, offset_x, offset_y, gutter, overlap_x, overlap_y,
             mode, weight, feather_px, background, alpha, *, checkpoint):
    tile_w, tile_h = size_ok(*tile_size)
    step_x = max(1, tile_w + gutter - overlap_x)
    step_y = max(1, tile_h + gutter - overlap_y)
    width = max(1, offset_x + (cols - 1) * step_x + tile_w)
    height = max(1, offset_y + (rows - 1) * step_y + tile_h)
    if tile_extents is not None:
        for (row, col), (w, h) in tile_extents.items():
            width = max(width, offset_x + col * step_x + w)
            height = max(height, offset_y + row * step_y + h)
    size = size_ok(width, height)
    image = Image.new("RGBA", size, (*ImageColor.getcolor(background, "RGB"), alpha))
    covered = None if mode in {"last", "alpha_over"} else Image.new("L", size)
    feather_x = feather_px or max(0, overlap_x - gutter)
    feather_y = feather_px or max(0, overlap_y - gutter)
    for row, col, tile in placements:
        checkpoint()
        paste_tile(image, covered, tile, offset_x + col * step_x, offset_y + row * step_y, mode, weight,
                   feather_x, feather_y)
    return image


def batch_placements(tiles, rows, cols, order):
    expected = rows * cols
    length = tiles.length if isinstance(tiles, Series) else 1
    if length != expected:
        raise ValueError(f"The grid needs {expected} tiles. Received {length}.")
    first = tiles.item(0) if isinstance(tiles, Series) else tiles

    def placements():
        for i in range(expected):
            tile = first if i == 0 else tiles.item(i)
            if not isinstance(tile, Image.Image) or tile.size != first.size:
                raise ValueError("Batch tiles must be images with matching dimensions.")
            yield (*cell(i, rows, cols, order), tile)

    if not isinstance(first, Image.Image):
        raise ValueError("The batch must contain images.")
    return first.size, placements()


def folder_placements(mapping, tile_size, normalize):
    for (row, col), file in sorted(mapping.items()):
        tile = open_image(file)
        if normalize and tile.size != tile_size:
            tile = resized(tile, *tile_size, method=1)
        yield row, col, tile


def export_mosaic(image, enabled, filetype, quality, basename, folder):
    if not enabled:
        return image, ""
    path, relative = named_export(exports_root(folder), basename, f".{filetype}", 4, False)
    save_image(image, path, filetype, quality, image_metadata(filetype))
    return image, relative
