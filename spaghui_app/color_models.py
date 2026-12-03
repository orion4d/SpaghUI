"""Color components in the graph and their conversion for display."""

import io
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageCms


COLOR_MODEL = "orion_color_model"
CMYK_ALPHA = "orion_cmyk_alpha"
YUV_RANGE = np.array([.872, 1.23], dtype=np.float32)
TO_RGB = {"HSV": cv2.COLOR_HSV2RGB, "HSL": cv2.COLOR_HLS2RGB}
FROM_RGB = {"HSV": cv2.COLOR_RGB2HSV, "HSL": cv2.COLOR_RGB2HLS}


def model_of(image):
    return image.info.get(COLOR_MODEL) or (image.mode if image.mode in {"CMYK", "LAB", "HSV"} else None)


def alpha_channel(image):
    if image.mode == "CMYK":
        return image.info.get(CMYK_ALPHA)
    return image.getchannel("A") if "A" in image.getbands() else None


@lru_cache(maxsize=2)
def profile(name):
    return ImageCms.createProfile(name)


def rgb_from_profile(image):
    """Use the embedded profile if Pillow can apply it to the pixels."""
    embedded = image.info.get("icc_profile")
    if not embedded and image.mode != "LAB":
        return None
    try:
        source = ImageCms.ImageCmsProfile(io.BytesIO(embedded)) if embedded else profile("LAB")
        result = ImageCms.profileToProfile(image, source, profile("sRGB"), outputMode="RGB")
    except (ImageCms.PyCMSError, OSError, ValueError):
        return None
    result.info.pop("icc_profile", None)
    return result


def normalized(image):
    return np.array(image, dtype=np.float32) / np.float32(255)


def byte_channels(values):
    return np.rint(np.clip(values, 0, 1) * 255).astype(np.uint8)


def decode_components(image, model):
    if image.mode in {"CMYK", "LAB", "HSV"} and model == image.mode:
        return normalized(display_image(image).convert("RGB"))
    if model == "CMYK":
        # Older workflows also pass explicitly packed C, M, Y and K in RGBA.
        packed = normalized(image.convert("RGBA"))
        return (1 - packed[..., :3]) * (1 - packed[..., 3:4])
    if image.mode in {"CMYK", "LAB", "HSV"}:
        image = display_image(image)
    value = normalized(image.convert("RGB"))
    if model == "YUV":
        if image.info.get(COLOR_MODEL) == model:
            value[..., 1:] = (value[..., 1:] - .5) * YUV_RANGE + .5
        return cv2.cvtColor(value, cv2.COLOR_YUV2RGB)
    if model in TO_RGB:
        value[..., 0] *= 360
        if model == "HSL":
            value = value[..., [0, 2, 1]]
        return cv2.cvtColor(value, TO_RGB[model])
    if model in {"LAB", "LCH"}:
        value[..., 0] *= 100
        if model == "LCH":
            radius, angle = value[..., 1] * 150, value[..., 2] * (2 * np.pi)
            value[..., 1], value[..., 2] = radius * np.cos(angle), radius * np.sin(angle)
        else:
            value[..., 1:] = value[..., 1:] * 255 - 128
        return cv2.cvtColor(value, cv2.COLOR_Lab2RGB)
    return value


def encode_components(value, model, alpha=None):
    if model == "Gray":
        value = cv2.cvtColor(value, cv2.COLOR_RGB2GRAY)
    elif model == "YUV":
        value = cv2.cvtColor(value, cv2.COLOR_RGB2YUV)
        value[..., 1:] = (value[..., 1:] - .5) / YUV_RANGE + .5
    elif model in FROM_RGB:
        value = cv2.cvtColor(value, FROM_RGB[model])
        value[..., 0] /= 360
        if model == "HSL":
            value = value[..., [0, 2, 1]]
    elif model == "CMYK":
        value = np.clip(value, 0, 1)
        peak = value.max(axis=2, keepdims=True)
        chroma = np.divide(peak - value, peak, out=np.zeros_like(value), where=peak > 0)
        packed = byte_channels(np.concatenate((chroma, 1 - peak), axis=2))
        result = Image.frombytes("CMYK", (packed.shape[1], packed.shape[0]), packed.tobytes())
        if alpha is not None:
            result.info[CMYK_ALPHA] = alpha
        return result
    elif model in {"LAB", "LCH"}:
        value = cv2.cvtColor(value, cv2.COLOR_RGB2Lab)
        value[..., 0] /= 100
        if model == "LCH":
            a, b = value[..., 1].copy(), value[..., 2].copy()
            value[..., 1], value[..., 2] = np.hypot(a, b) / 150, (np.arctan2(b, a) / (2 * np.pi)) % 1
        else:
            value[..., 1:] = (value[..., 1:] + 128) / 255
    result = Image.fromarray(byte_channels(value))
    if alpha is not None:
        result = result.convert("RGBA")
        result.putalpha(alpha)
    if model not in {"RGB", "Gray"}:
        result.info[COLOR_MODEL] = model
    return result


def display_image(image):
    model = image.info.get(COLOR_MODEL)
    if model:
        result = Image.fromarray(byte_channels(decode_components(image, model)))
    elif image.mode == "CMYK":
        result = rgb_from_profile(image)
        if result is None:
            result = image.convert("RGB")
            result.info.pop("icc_profile", None)
    elif image.mode == "LAB":
        result = rgb_from_profile(image)
        if result is None:
            raise ValueError("The image's Lab profile could not be converted to sRGB.")
    elif image.mode in {"HSV", "YCbCr"}:
        result = image.convert("RGB")
    else:
        return image
    alpha = alpha_channel(image)
    if alpha is not None:
        result.info.pop(CMYK_ALPHA, None)
        result.putalpha(alpha)
    return result
