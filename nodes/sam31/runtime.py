"""Model loading, shared detection and mask operations. Do not retain a GPU model."""

from hashlib import sha256
from pathlib import Path

from PIL import Image, ImageChops, ImageFilter, ImageOps

from nodes.segmentation_common import device_for
from studio_log import log


def resolve(path, device):
    from model_paths import resolve_model

    if not path.strip():
        raise ValueError("Select SAM 3.1 Multiplex in Models.")
    file = Path(resolve_model("diffusion_models", path.strip()))
    if file.suffix.lower() != ".safetensors" or not file.is_file():
        raise ValueError("Download SAM 3.1 Multiplex under Models → Segmentation and check Weights.")
    return file, device_for(device, 4)


def signature(file):
    s = file.stat()
    return file, s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def cache_key(file, device, image):
    return signature(file), device, image.size, sha256(image.tobytes()).digest()


def network(file, device, build, check, *, decoder_only=False):
    import torch
    from safetensors import SafetensorError
    from safetensors.torch import load_file

    check()
    try:
        # mmap on CPU. Only modules used in this pass move to the execution device.
        state = load_file(str(file), device="cpu")
        if "tracker.model.output_valid_embed" not in state:
            raise ValueError("Missing multiplex weights.")
        model = build(state)
        if decoder_only:
            model.vision_encoder = None
        del state
    except (SafetensorError, KeyError, RuntimeError, ValueError, IndexError) as exc:
        raise ValueError("Incompatible checkpoint. Select SAM 3.1 Multiplex FP16 from Models.") from exc
    check()
    dtype = torch.float32
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return model.eval().to(device=device, dtype=dtype)


_last_detections = None


def detections(image, file, device, phrases, threshold, check):
    from .detector import make_detector, detect
    from .tokenizer import tokenize

    global _last_detections
    # Cache raw detections, independent of order, selection or exclusion.
    key = cache_key(file, device, image), frozenset(phrases), threshold
    cached = _last_detections
    if cached and cached[0] == key:
        return cached[1]

    # Validate each concept before loading weights, including exclusions.
    tokens = {phrase: tokenize(phrase) for phrase in dict.fromkeys(phrases)}
    model = network(file, device, make_detector, check)
    found = detect(model, image, tokens, threshold, check)
    del model
    check()
    size = sum(map(len, found.values())) * image.width * image.height
    if size <= 64 * 1024**2 and signature(file) == key[0][0]:
        _last_detections = key, found
    return found


def choose(found, device, order, index):
    if order == "area":
        found = sorted(found, key=lambda pair: pair[1].histogram()[255], reverse=True)
    elif order == "x":
        found = sorted(found, key=lambda pair: pair[1].getbbox()[0])
    else:
        found = sorted(found, key=lambda pair: pair[0], reverse=True)
    count = len(found)
    if index > count:
        raise ValueError(f"SAM 3.1 found {count} object(s). Choose an available number or 0 for all.")
    log.info("SAM 3.1 · %s · %d match(es) · %s", device, count, f"object {index}" if index else "all")
    return (found if not index else [found[index - 1]]), count


def combine(masks, size):
    result = Image.new("L", size)
    for mask in masks:
        result = ImageChops.lighter(result, mask)
    return result


def refine(image, mask, expand, feather, invert):
    if expand:
        import cv2
        import numpy as np

        width = 2 * abs(expand) + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))
        op = cv2.dilate if expand > 0 else cv2.erode
        mask = Image.fromarray(op(np.asarray(mask), kernel))
    if feather:
        mask = mask.filter(ImageFilter.GaussianBlur(feather))
    if invert:
        mask = ImageOps.invert(mask)
    if "A" in image.getbands():
        mask = ImageChops.multiply(mask, image.getchannel("A"))
    return mask


def cutout(image, mask):
    result = image.convert("RGBA")
    result.putalpha(mask)
    return result


def overlay(image, mask):
    result = image.convert("RGB")
    result.paste((30, 222, 181), mask=mask.point(lambda x: x * .46))
    return result
