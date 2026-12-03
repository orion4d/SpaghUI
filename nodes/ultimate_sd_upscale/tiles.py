"""Tile planning and feathered compositing, independent of inference libraries."""
from dataclasses import dataclass
from math import ceil

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


@dataclass(frozen=True)
class Tile:
    rect: tuple
    padding: int
    blur: int
    denoise: float
    phase: str


def clipped(rect, size):
    left, top, right, bottom = rect
    return max(0, left), max(0, top), min(size[0], right), min(size[1], bottom)


def plan(size, tile_width, tile_height, mode, padding, blur, denoise,
         seam_mode, seam_width, seam_padding, seam_blur, seam_denoise):
    width, height = size
    columns, rows = ceil(width / tile_width), ceil(height / tile_height)
    result = []
    if mode != "none" and denoise > 0:
        cells = [(row, column) for row in range(rows) for column in range(columns)]
        if mode == "chess":
            cells.sort(key=lambda item: (item[0] + item[1]) % 2)
        for row, column in cells:
            rect = clipped((column * tile_width, row * tile_height,
                            (column + 1) * tile_width, (row + 1) * tile_height), size)
            result.append(Tile(rect, padding, blur, denoise, "Redraw"))
    if seam_mode != "none" and seam_denoise > 0:
        vertical = range(tile_width, width, tile_width)
        horizontal = range(tile_height, height, tile_height)
        x_span = seam_width if seam_mode == "band" else tile_width
        y_span = seam_width if seam_mode == "band" else tile_height
        for x in vertical:
            for y in range(0, height, tile_height):
                rect = clipped((x - x_span // 2, y, x + (x_span + 1) // 2, y + tile_height), size)
                result.append(Tile(rect, seam_padding, seam_blur, seam_denoise, "Vertical seam"))
        for y in horizontal:
            for x in range(0, width, tile_width):
                rect = clipped((x, y - y_span // 2, x + tile_width, y + (y_span + 1) // 2), size)
                result.append(Tile(rect, seam_padding, seam_blur, seam_denoise, "Horizontal seam"))
        if seam_mode == "half_intersections":
            for y in horizontal:
                for x in vertical:
                    rect = clipped((x - tile_width // 2, y - tile_height // 2,
                                    x + (tile_width + 1) // 2, y + (tile_height + 1) // 2), size)
                    result.append(Tile(rect, seam_padding, seam_blur, seam_denoise, "Seam intersection"))
    return result


def window(canvas, tile, base_size, uniform):
    left, top, right, bottom = tile.rect
    width = (max(base_size[0], right - left) if uniform else right - left) + 2 * tile.padding
    height = (max(base_size[1], bottom - top) if uniform else bottom - top) + 2 * tile.padding
    width, height = ceil(width / 32) * 32, ceil(height / 32) * 32
    # Shift the context window inside the canvas where possible. Replicate the
    # edge only when the image itself is smaller than the working tile.
    x = max(0, min(left - tile.padding, canvas.width - width))
    y = max(0, min(top - tile.padding, canvas.height - height))
    available = canvas.crop((x, y, min(x + width, canvas.width), min(y + height, canvas.height)))
    if available.size != (width, height):
        pixels = np.asarray(available)
        pixels = np.pad(pixels, ((0, height - available.height), (0, width - available.width), (0, 0)), mode="edge")
        available = Image.fromarray(pixels)
    mask = Image.new("L", (width, height), 0)
    ImageDraw.Draw(mask).rectangle((left - x, top - y, right - x - 1, bottom - y - 1), fill=255)
    if tile.blur:
        mask = mask.filter(ImageFilter.GaussianBlur(tile.blur))
    return available, mask, (x, y)


def composite(canvas, refined, mask, origin):
    x, y = origin
    width, height = min(refined.width, canvas.width - x), min(refined.height, canvas.height - y)
    if width <= 0 or height <= 0:
        return
    box = (0, 0, width, height)
    canvas.paste(refined.convert("RGB").crop(box), origin, mask.crop(box))
