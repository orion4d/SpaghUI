"""Bounded-memory, offline Video Depth Anything Small inference."""

from itertools import chain, islice

import cv2
import numpy as np
import torch
from safetensors import SafetensorError
from safetensors.torch import load_file

from .temporal_model import VideoDepthSmall, WINDOW


# At every boundary the model sees the global and local reference images
# followed by the last eight images from the previous window.
_ANCHORS = (0, 12)
_OVERLAP = 8
_SPLIT = WINDOW - _OVERLAP
_CONTEXT = (*_ANCHORS, *range(_SPLIT, WINDOW))
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _load(path, device):
    with torch.device("meta"):
        model = VideoDepthSmall()
    try:
        if path.suffix.lower() == ".safetensors":
            state = load_file(str(path), device="cpu")
        else:
            state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True, assign=True)
    except (RuntimeError, TypeError, SafetensorError) as exc:
        raise ValueError(f"Select the Video Depth Anything Small checkpoint in Models instead of {path.name}.") from exc
    return model.eval().to(device=device, dtype=torch.float32)


def _size(width, height, resolution):
    scale = min(resolution / min(width, height), 2 * resolution / max(width, height))
    return tuple(14 * max(1, round(length * scale / 14)) for length in (width, height))


def _images(frames, size, check):
    for frame in frames:
        check()
        rgb = np.asarray(frame if frame.mode == "RGB" else frame.convert("RGB"), dtype=np.float32)
        rgb /= 255.0
        resized = cv2.resize(rgb, size, interpolation=cv2.INTER_CUBIC)
        del rgb, frame
        yield (resized - _MEAN) / _STD


def _window(model, images, context, device, check):
    """Process each source image once, reusing only projected CPU feature maps."""
    check()
    chunks = []
    count = 0
    if context is not None:
        chunks.append(tuple(x.to(device) for x in context))
        count = len(_CONTEXT)
    added = 0
    # Upstream Series can be lazy. Evaluate them outside this network's autocast.
    while count < WINDOW:
        batch = list(islice(images, min(4, WINDOW - count)))
        if not batch:
            break
        with torch.inference_mode(), torch.autocast(device_type=device, enabled=device == "cuda"):
            pixels = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).to(device)
            chunks.append(model.encode(pixels, check))
        added += len(batch)
        count += len(batch)

    with torch.inference_mode(), torch.autocast(device_type=device, enabled=device == "cuda"):
        # The final frame is repeated to complete the temporal positions.
        features = []
        for parts in zip(*chunks):
            maps = torch.cat(parts, dim=0)
            if count < WINDOW:
                pad = maps[-1:].expand(WINDOW - count, -1, -1, -1)
                maps = torch.cat((maps, pad), dim=0)
            features.append(maps)
        del chunks
        next_context = tuple(x[list(_CONTEXT)].cpu() for x in features) if count > _SPLIT else None
        depth = model(features, check, count).numpy()

    if not np.isfinite(depth).all():
        raise ValueError("Video Depth Anything returned non-finite depth values.")
    return depth, next_context, added


def _align(depth, reference, tail):
    """Fit one affine depth transform across both anchors and blend the overlap."""
    source = depth[:2].astype(np.float64)
    mean = source.mean()
    source -= mean
    variance = np.sum(source * source)
    if variance > 1e-12:
        scale = np.sum(source * reference) / variance
        shift = reference.mean(dtype=np.float64) - mean * scale
        depth *= scale
        depth += shift
        np.maximum(depth, 0, out=depth)
    for i, old in enumerate(tail):
        fraction = i / (_OVERLAP - 1)
        depth[2 + i] = (1 - fraction) * old + fraction * depth[2 + i]


def predict(frames, path, resolution, device, check):
    """Yield per-frame float32 relative inverse depth at the model working size.

    Input is a single-pass iterable of equally sized PIL frames. The caller
    handles clip-wide normalization and bilinear restoration to source size.
    """
    check()
    source = iter(frames)
    first = next(source, None)
    if first is None:
        return
    size = _size(*first.size, resolution)
    images = _images(chain((first,), source), size, check)
    del first
    model = _load(path, device)
    context = reference = tail = None
    while True:
        depth, context, added = _window(model, images, context, device, check)
        start = 0
        valid = added
        if reference is not None:
            _align(depth, reference, tail)
            start = len(_ANCHORS)
            valid += start + len(tail)

        # Hold back only the maps that another temporal window can revise.
        for index in range(start, min(_SPLIT, valid)):
            check()
            yield depth[index].copy()
        if valid <= _SPLIT:
            return

        reference = np.stack((depth[0] if reference is None else reference[0], depth[_ANCHORS[1]]))
        tail = depth[_SPLIT:valid].copy()
        del depth
