"""Shared raster primitives used by the local image nodes."""

import cv2
import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont
from scipy import ndimage

from imaging import MAX_IMAGE_PIXELS


def size_ok(width, height):
    if min(width, height) < 1 or width * height > MAX_IMAGE_PIXELS:
        raise ValueError("The output must contain between 1 pixel and 40.96 megapixels.")
    return width, height


def pixels(image, mode=None):
    if mode and image.mode != mode:
        image = image.convert(mode)
    return np.asarray(image, dtype=np.float32) / np.float32(255)


def image_from(values):
    size_ok(values.shape[1], values.shape[0])
    if values.ndim == 3 and values.shape[2] == 1:
        values = values[..., 0]
    data = np.clip(np.nan_to_num(values), 0, 1)
    return Image.fromarray(np.rint(data * 255).astype(np.uint8))


def adjust(image, operation):
    values = pixels(image)
    if image.mode != "RGBA":
        return image_from(operation(values))
    return image_from(np.dstack((operation(values[..., :3]), values[..., 3])))


def require_same(*images):
    if len({item.size for item in images if isinstance(item, Image.Image)}) > 1:
        raise ValueError("The images must have matching dimensions.")


def color(value):
    if isinstance(value, str):
        try:
            return np.asarray(ImageColor.getrgb(value), dtype=np.float32) / 255
        except ValueError as exc:
            raise ValueError("Invalid color. Use #RRGGBB or #RRGGBBAA.") from exc
    expected = {"grayscale": 1, "rgb": 3, "rgba": 4}.get(value.get("kind"))
    channels = value.get("values")
    if not expected or not isinstance(channels, list) or len(channels) != expected:
        raise ValueError("Invalid color.")
    result = np.asarray(channels, dtype=np.float32)
    if not np.isfinite(result).all() or np.any((result < 0) | (result > 1)):
        raise ValueError("Color components must be between 0 and 1.")
    return result


def color_as(value, bands):
    result = color(value)
    if bands == 1:
        return np.array([result[0] if len(result) == 1 else np.dot(result[:3], [.299, .587, .114])])
    if len(result) == 1:
        result = np.repeat(result, 3)
    if bands == 4 and len(result) == 3:
        return np.append(result, 1)
    return result[:bands]


def solid(value, width, height, bands=None):
    size_ok(width, height)
    bands = bands or len(color(value))
    return image_from(np.broadcast_to(color_as(value, bands), (height, width, bands)))


def from_color_or_image(value, size, mode):
    if isinstance(value, Image.Image):
        if value.size != size:
            raise ValueError("The images must have matching dimensions.")
        return value.convert(mode)
    return solid(value, *size, len(mode) if mode != "L" else 1)


def gaussian(values, radius_x, radius_y=None, *, mode="mirror"):
    if radius_y is None:
        radius_y = radius_x
    sigma = (radius_y, radius_x) if values.ndim == 2 else (radius_y, radius_x, 0)
    return ndimage.gaussian_filter(values, sigma, mode=mode)


def cubic_kernel(distance, b, c):
    first = ((12 - 9*b - 6*c)*distance**3 + (-18 + 12*b + 6*c)*distance**2 + 6 - 2*b) / 6
    second = ((-b - 6*c)*distance**3 + (6*b + 30*c)*distance**2 +
              (-12*b - 48*c)*distance + 8*b + 24*c) / 6
    return np.where(distance < 1, first, np.where(distance < 2, second, 0))


def interpolation_kernel(method):
    if method == 5:
        return 1, lambda x: np.where(x < 1, (1-x)**2 * (1+2*x), 0)
    if method == 6:
        return 2, lambda x: cubic_kernel(x, 1/3, 1/3)
    if method == 7:
        return 2, lambda x: cubic_kernel(x, 1, 0)
    if method == 9:
        return 3, lambda x: np.where(x < 3, np.sinc(x) * (.5 + .5*np.cos(np.pi*x/3)), 0)
    if method == 10:
        return 2, lambda x: np.where(x < 1, (1+x)*(1-x)*(2-x)/2,
                                     np.where(x < 2, -(x-1)*(x-2)*(x-3)/6, 0))
    return 2, lambda x: np.where(x < 2, np.exp(-2*x*x), 0)


def resize_axis(values, length, axis, support, kernel):
    samples = np.moveaxis(values, axis, 0)
    source_length = samples.shape[0]
    if source_length == length:
        return values
    scale = source_length / length
    shrink = max(1, scale)
    margin = int(np.ceil(support * shrink))
    result = np.zeros((length, *samples.shape[1:]), dtype=np.float32)
    stride = max(1, 2_000_000 // samples[0].size)
    expansion = (slice(None),) + (None,) * (samples.ndim - 1)
    for start in range(0, length, stride):
        end = min(length, start + stride)
        position = (np.arange(start, end) + .5)*scale - .5
        anchor = np.floor(position).astype(np.int64)
        total = np.zeros(end - start, dtype=np.float32)
        for offset in range(-margin, margin + 1):
            index = anchor + offset
            weight = kernel(np.abs(index - position) / shrink).astype(np.float32)
            total += weight
            result[start:end] += samples[np.clip(index, 0, source_length - 1)] * weight[expansion]
        result[start:end] /= total[expansion]
    return np.moveaxis(result, 0, axis)


def resized(image, width, height, method=-1, separate_alpha=False):
    size_ok(width, height)
    if (width, height) == image.size:
        return image
    if method == -1:
        method = 4 if width < image.width and height < image.height else 1
    pillow_filters = {0: Image.Resampling.NEAREST, 1: Image.Resampling.LANCZOS, 2: Image.Resampling.BILINEAR,
                      3: Image.Resampling.BICUBIC, 4: Image.Resampling.BOX, 8: Image.Resampling.HAMMING}
    if method not in pillow_filters:
        support, kernel = interpolation_kernel(method)
        intermediate = min(image.width, width * 4), min(image.height, height * 4)
        if intermediate != image.size:
            image = image.resize(intermediate, Image.Resampling.BOX)
        values = pixels(image)
        premultiply = image.mode == "RGBA" and not separate_alpha
        if premultiply:
            values[..., :3] *= values[..., 3:4]
        if width * image.height < image.width * height:
            values = resize_axis(resize_axis(values, width, 1, support, kernel), height, 0, support, kernel)
        else:
            values = resize_axis(resize_axis(values, height, 0, support, kernel), width, 1, support, kernel)
        if premultiply:
            alpha = values[..., 3:4]
            np.divide(values[..., :3], alpha, out=values[..., :3], where=alpha > 1e-6)
            values[..., :3][alpha[..., 0] <= 1e-6] = 0
        return image_from(values)
    sampling = pillow_filters[method]
    if separate_alpha and image.mode == "RGBA":
        result = image.convert("RGB").resize((width, height), sampling)
        result.putalpha(image.getchannel("A").resize((width, height), sampling))
        return result
    return image.resize((width, height), sampling)


def content_box(image, threshold):
    plane = image.getchannel("A") if image.mode == "RGBA" else image.convert("L")
    level = threshold * 255 / 100
    return plane.point(lambda sample: 255 if sample > level else 0).getbbox()


def text_font(size, bold=False, italic=False):
    variant = "DejaVuSans"
    if bold and italic:
        variant += "-BoldOblique"
    elif bold:
        variant += "-Bold"
    elif italic:
        variant += "-Oblique"
    try:
        return ImageFont.truetype(variant + ".ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def anchor_position(name, width, height):
    vertical, _, horizontal = name.partition("_")
    if name == "centered":
        return round(width / 2), round(height / 2)
    return round(width * {"left": 0, "centered": .5, "right": 1}[horizontal]), round(
        height * {"top": 0, "centered": .5, "bottom": 1}[vertical])


def text_image(text, width, height, ink, *, bold=False, italic=False, align="center", anchor="centered"):
    canvas = Image.new("RGBA", size_ok(width, height))
    if not text:
        return canvas
    painter = ImageDraw.Draw(canvas)
    font = text_font(max(1, int(height * .7 / max(1, len(text.splitlines())))), bold, italic)
    left, top, right, bottom = painter.multiline_textbbox((0, 0), text, font=font, align=align)
    x, y = anchor_position(anchor, width - right + left, height - bottom + top)
    painter.multiline_text((x - left, y - top), text, font=font, align=align,
                           fill=tuple(np.rint(color_as(ink, 4) * 255).astype(int)))
    return canvas
