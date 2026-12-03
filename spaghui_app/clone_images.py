"""Raster layout and alpha compositing for the clone nodes."""

from functools import lru_cache
from math import ceil, cos, radians, sin
from pathlib import Path
from random import Random

from PIL import Image, ImageChops, ImageColor

from image_folders import image_files, open_image
from raster import resized, size_ok
from utility_fields import choice, flag, number, text


OUTPUTS = (("out", "Image", "image"), ("out_mask", "Mask", "image"))
CANVAS = (
    number("canvas_width", "Canvas width", 1024, minimum=1, maximum=32768, step=1),
    number("canvas_height", "Canvas height", 1024, minimum=1, maximum=32768, step=1),
    flag("use_background", "Use background"),
    text("background_hex", "Background color", "#00000000", maximum=32, accepts_number=False),
)
GRID_MODES = (("custom", "Custom size"), ("auto_from_grid", "Fit grid"))
GRID = (
    number("count_x", "Columns", 4, minimum=1, maximum=4096, step=1),
    number("count_y", "Rows", 4, minimum=1, maximum=4096, step=1),
    number("spacing_x", "Horizontal spacing", 20, minimum=-10000, maximum=10000, step=1),
    number("spacing_y", "Vertical spacing", 20, minimum=-10000, maximum=10000, step=1),
    number("offset_x", "Offset X", 0, minimum=-10000, maximum=10000, step=1),
    number("offset_y", "Offset Y", 0, minimum=-10000, maximum=10000, step=1),
    number("row_offset_x", "Odd row offset X", 0, minimum=-10000, maximum=10000, step=1),
    number("col_offset_y", "Odd column offset Y", 0, minimum=-10000, maximum=10000, step=1),
    number("rotation", "Clone rotation", 0, minimum=-1440, maximum=1440, step=.1),
)
CIRCLE = (
    number("radius", "Radius", 300, minimum=0, maximum=100000, step="any"),
    number("count", "Number of clones", 12, minimum=1, maximum=20000, step=1),
    number("rotate", "Start angle", 0, minimum=-1440, maximum=1440, step=.1),
    number("sweep", "Sweep angle", 360, minimum=-360, maximum=360, step=.1),
    choice("orientation", "Orientation", "fixed", (("fixed", "Fixed"), ("inward", "Face center"))),
    number("object_rotation", "Clone rotation", 0, minimum=-1440, maximum=1440, step=.1),
)
APPEARANCE = (
    number("scale", "Scale", 1, minimum=.01, maximum=10, step=.01),
    number("opacity", "Opacity", 1, minimum=0, maximum=1, step=.01),
)
SHUFFLE = (flag("shuffle", "Shuffle"), number("seed", "Shuffle seed", 0, minimum=0, maximum=2**31-1, step=1))


def folder_sprites(directory, path, shuffle, seed):
    files = image_files(directory, path)
    if shuffle:
        Random(seed).shuffle(files)
    return files


def sprites(sources, mask, scale, opacity):
    @lru_cache(maxsize=4)
    def sprite(index, angle):
        source = sources[index]
        if isinstance(source, Path):
            source = open_image(source)
        image = source.convert("RGBA")
        if mask is not None:
            clip = resized(mask.convert("L"), *image.size, method=1)
            image.putalpha(ImageChops.multiply(image.getchannel("A"), clip))
        if scale != 1:
            image = resized(image, max(1, int(image.width * scale)), max(1, int(image.height * scale)), method=1)
        if angle:
            if angle % 90:
                cosine, sine = abs(cos(radians(angle))), abs(sin(radians(angle)))
                size_ok(ceil(image.width * cosine + image.height * sine) + 1,
                        ceil(image.width * sine + image.height * cosine) + 1)
            image = image.rotate(angle, expand=True, resample=Image.Resampling.BICUBIC)
        if opacity < 1:
            image.putalpha(image.getchannel("A").point([int(value * opacity) for value in range(256)]))
        return image

    return sprite


def canvas(width, height, use_background, background):
    size = size_ok(width, height)
    fill = ImageColor.getcolor(background, "RGBA") if use_background else (0, 0, 0, 0)
    return Image.new("RGBA", size, fill), Image.new("L", size)


def place(image, mask, sprite, x, y):
    left, top = max(0, x), max(0, y)
    right, bottom = min(image.width, x + sprite.width), min(image.height, y + sprite.height)
    if left >= right or top >= bottom:
        return
    box = (left, top, right, bottom)
    image.alpha_composite(sprite, (left, top), (left - x, top - y, right - x, bottom - y))
    opacity = sprite.getchannel("A").crop((left - x, top - y, right - x, bottom - y))
    mask.paste(ImageChops.lighter(mask.crop(box), opacity), (left, top))


def grid(sources, mask, canvas_mode, width, height, use_background, background, columns, rows, gap_x, gap_y,
         offset_x, offset_y, row_shift, column_shift, rotation, scale, opacity, *, checkpoint):
    total = rows * columns
    if total > 50000:
        raise ValueError("The grid supports up to 50,000 clones.")
    sources = sources[:total]
    sprite = sprites(sources, mask, scale, opacity)
    step_x, step_y = sprite(0, rotation).size
    step_x += gap_x
    step_y += gap_y
    positions = [(offset_x + col * step_x + (row % 2) * row_shift,
                  offset_y + row * step_y + (col % 2) * column_shift)
                 for row in range(rows) for col in range(columns)]
    left = top = 0
    if canvas_mode == "match_input":
        width, height = sources[0].size
    elif canvas_mode == "auto_from_grid":
        left = min(0, min(x for x, _ in positions))
        top = min(0, min(y for _, y in positions))
        sizes = []
        for index in range(len(sources)):
            checkpoint()
            sizes.append(sprite(index, rotation).size)
        width = max(x + sizes[i % len(sizes)][0] for i, (x, _) in enumerate(positions)) - left
        height = max(y + sizes[i % len(sizes)][1] for i, (_, y) in enumerate(positions)) - top
    image, coverage = canvas(width, height, use_background, background)
    for index, (x, y) in enumerate(positions):
        if index % 16 == 0:
            checkpoint()
        place(image, coverage, sprite(index % len(sources), rotation), x - left, y - top)
    return image, coverage


def circle(sources, mask, width, height, use_background, background, radius, count, start_angle, sweep,
           orientation, rotation, scale, opacity, *, checkpoint):
    image, coverage = canvas(width, height, use_background, background)
    sprite = sprites(sources[:count], mask, scale, opacity)
    divisor = count if abs(sweep) == 360 else max(1, count - 1)
    for index in range(count):
        if index % 16 == 0:
            checkpoint()
        angle = start_angle + sweep * index / divisor
        direction = rotation + (90 - angle if orientation == "inward" else 0)
        clone = sprite(index % len(sources), direction % 360)
        x = round(width / 2 + radius * cos(radians(angle)) - clone.width / 2)
        y = round(height / 2 + radius * sin(radians(angle)) - clone.height / 2)
        place(image, coverage, clone, x, y)
    return image, coverage
