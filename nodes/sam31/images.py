"""Image prompts and one cached interactive feature pyramid in host memory."""

from hashlib import sha256
import json
from math import ceil
from tempfile import SpooledTemporaryFile
from typing import NamedTuple

from PIL import Image, ImageChops

from nodes.segmentation_common import mask_preview, model_rgb
from .runtime import cache_key, choose, combine, cutout, detections, network, refine, resolve, signature


def _result(image, mask, count, score, settings):
    mask = refine(image, mask, *settings)
    x, y, right, bottom = mask.getbbox() or (0, 0, 0, 0)
    preview = mask_preview(image, mask, (30, 222, 181), .46)
    return (mask, cutout(image, mask), preview, x, y, right - x, bottom - y,
            count, float(score))


def _visible(image):
    """Clip detections to visible pixels. Fractional alpha is applied once in refine()."""
    if "A" in image.getbands():
        alpha = image.getchannel("A")
        if alpha.getextrema()[0] == 0:
            return alpha.point(lambda v: 255 if v else 0)
    return None


def concepts(prompt):
    """Split only at commas. A leading minus applies to the whole phrase."""
    include, exclude = [], []
    for item in prompt.split(","):
        phrase = " ".join(item.lower().split())
        if not phrase:
            continue
        negative = phrase.startswith(("-", "−"))
        if negative:
            phrase = phrase[1:].strip()
            if not phrase:
                raise ValueError("Enter an object after the minus sign, e.g. person, -hat.")
        group = exclude if negative else include
        if phrase not in group:
            group.append(phrase)
    if not include:
        raise ValueError("Include at least one object, e.g. person, wine glass, -hat.")
    return include, exclude


def select(image, file, device, prompt, threshold, order, index, check):
    """Share one encoding across concepts and keep individual masks for video tracking."""
    include, exclude = concepts(prompt)
    found = detections(model_rgb(image), file, device, include + exclude, threshold, check)
    matches = [obj for phrase in include for obj in found[phrase]]
    visible = _visible(image)
    if visible is not None:
        clipped = ((score, ImageChops.darker(part, visible)) for score, part in matches)
        matches = [(score, part) for score, part in clipped if part.getbbox()]
    objects, count = choose(matches, device, order, index)
    if exclude and objects:
        # Exclusions affect the selected masks, never the indexing of the inclusions.
        removed = combine((m for phrase in exclude for _, m in found[phrase]), image.size)
        for i, (score, part) in enumerate(objects):
            check()
            objects[i] = score, ImageChops.subtract(part, removed)
    return objects, count


def segment(image, path, device, prompt, threshold, order, index, *settings, check):
    import torch

    check()
    file, device = resolve(path, device)
    with torch.inference_mode():
        objects, count = select(image, file, device, prompt, threshold, order, index, check)
        mask = combine((m for _, m in objects), image.size)
        check()
        return _result(image, mask, count, max((score for score, _ in objects), default=0), settings)


def selection(raw):
    def coordinate(v):
        return type(v) in (float, int) and 0 <= v <= 1

    try:
        data = json.loads(raw or "{}")
    except (ValueError, RecursionError):
        data = None
    if not isinstance(data, dict):
        raise ValueError("Invalid selection. Open Edit selection to replace it.")
    points = data.get("points", [])
    # Older saved selections hold one rectangle under "box".
    boxes = data.get("boxes", [] if data.get("box") is None else [data["box"]])
    if not isinstance(points, list) or len(points) > 128 or any(
        not isinstance(p, list) or len(p) != 3 or not all(map(coordinate, p))
        or p[2] not in (0, 1) for p in points
    ):
        raise ValueError("Select at most 128 valid foreground or background points.")
    if not isinstance(boxes, list) or len(boxes) > 128 or any(
        not isinstance(b, list) or len(b) != 4 or not all(map(coordinate, b))
        or b[0] >= b[2] or b[1] >= b[3] for b in boxes
    ):
        raise ValueError("Select at most 128 rectangles with positive width and height.")
    # Older workflows can contain a negative click on top of a positive one.
    # Match the editor by keeping the last click at each position.
    unique = {}
    for point in points:
        key = tuple(point[:2])
        unique.pop(key, None)
        unique[key] = point
    points = list(unique.values())
    if not boxes and not any(p[2] for p in points):
        raise ValueError("Click Edit selection and add a positive point or a rectangle.")
    return points, boxes


def _prompts(points, boxes, size):
    """One decoder pass per rectangle or free positive point, sharing image features."""
    groups = [([], box) for box in boxes]
    bounds = list(boxes)
    owners = []
    for x, y, included in points:
        # Match the editor: smallest containing box, most recent on equal areas.
        owner, area = None, float("inf")
        for i, (x0, y0, x1, y1) in enumerate(boxes):
            if x0 <= x <= x1 and y0 <= y <= y1:
                candidate = (x1 - x0) * (y1 - y0)
                if candidate <= area:
                    owner, area = i, candidate
        if owner is None and included:
            owner = len(groups)
            groups.append(([], None))
            bounds.append((x, y, x, y))
        owners.append(owner)

    # Assign loose exclusions only after all subjects are known, even when
    # the negative point was placed first. Measure distance in image pixels.
    width, height = size
    for point, owner in zip(points, owners):
        if owner is None:
            x, y, _ = point

            def distance(i):
                x0, y0, x1, y1 = bounds[i]
                dx = max(x0 - x, 0, x - x1) * width
                dy = max(y0 - y, 0, y - y1) * height
                return dx * dx + dy * dy

            owner = min(range(len(bounds)), key=distance)
        groups[owner][0].append(point)
    return groups


def _has_visible_input(visible, clicks, box):
    # A click on a fully transparent background can select stray edges elsewhere.
    w, h = visible.size
    if box:
        x0, y0, x1, y1 = box
        region = int(x0 * w), int(y0 * h), ceil(x1 * w), ceil(y1 * h)
        return visible.crop(region).getbbox() is not None
    return any(included and visible.getpixel((min(int(x * w), w - 1), min(int(y * h), h - 1)))
               for x, y, included in clicks)


class _MaskKey(NamedTuple):
    area: int
    bounds: tuple[int, int, int, int]
    digest: bytes
    offset: int

    def read(self, store):
        import numpy as np

        x0, y0, x1, y1 = self.bounds
        stride = (x1 + 7) // 8 - x0 // 8
        store.seek(self.offset)
        data = store.read(stride * (y1 - y0))
        return np.frombuffer(data, dtype=np.uint8).reshape(y1 - y0, stride)


def _count_key(mask, bounds, store):
    """Pack a binary crop on whole-byte boundaries shared by every prediction."""
    import numpy as np

    x0, y0, x1, y1 = bounds
    crop = np.asarray(mask)[y0:y1, (x0 // 8) * 8:x1]
    packed = np.packbits(crop, axis=1)
    key = _MaskKey(int(np.count_nonzero(crop)), bounds, sha256(packed).digest(), store.tell())
    store.write(packed)
    return key


def _object_count(keys, store, check):
    """Count largest first, breaking ties by geometry and content, never click order."""
    import numpy as np

    unique = []
    for key in sorted(keys, reverse=True):
        check()
        x0, y0, x1, y1 = key.bounds
        current = None
        for other in unique:
            if 20 * key.area < 19 * other.area:
                continue
            a, b, c, d = other.bounds
            left, top, right, bottom = max(x0, a), max(y0, b), min(x1, c), min(y1, d)
            if left >= right or top >= bottom:
                continue
            # IoU >= 19/20 iff 39 * intersection >= 19 * (area1 + area2).
            # Reject impossible pairs before reading any packed pixels.
            target = 19 * (key.area + other.area)
            if 39 * (right - left) * (bottom - top) < target:
                continue
            if current is None:
                current = key.read(store)
            start, end = left // 8, (right + 7) // 8
            first = current[top-y0:bottom-y0, start-x0//8:end-x0//8]
            second = other.read(store)[top-b:bottom-b, start-a//8:end-a//8]
            intersection = int(np.bitwise_count(first & second).sum())
            if 39 * intersection >= target:
                break
        else:
            unique.append(key)
    return len(unique)


_last_features = None


def interactive(image, path, device, raw, refine_selection, *settings, check, context):
    import torch
    from .clicks import encode, make_tracker, predict

    global _last_features
    check()
    if context is not None:
        context.inputs["image"] = context.image(image, "input_image")
        context.params["selection"] = raw
        context.save()
    points, boxes = selection(raw)
    prompts = _prompts(points, boxes, image.size)
    file, device = resolve(path, device)
    rgb = model_rgb(image)
    visible = _visible(image)
    key = cache_key(file, device, rgb)
    previous = _last_features
    hit = previous is not None and previous[0] == key
    # Keep one bit per pixel for exact IoU. Spill large sets of crops to a
    # temporary file, closed on success, cancellation or decoder failure.
    with SpooledTemporaryFile(max_size=32 * 1024**2) as store, torch.inference_mode():
        model = network(file, device, make_tracker, check, decoder_only=hit)
        if hit:
            features = [f.to(device) for f in previous[1]]
        else:
            features = encode(model, rgb)
            if signature(file) == key[0]:
                _last_features = key, tuple(f.cpu() for f in features)
        mask = None
        score = 0.
        keys = []
        for clicks, rectangle in prompts:
            check()
            if visible is not None and not _has_visible_input(visible, clicks, rectangle):
                continue
            confidence, part = predict(model, features, image.size, clicks, rectangle, refine=refine_selection)
            if visible is not None:
                part = ImageChops.darker(part, visible)
            bounds = part.getbbox()
            if bounds:
                if len(prompts) > 1:
                    keys.append(_count_key(part, bounds, store))
                score = max(score, confidence)
                mask = part if mask is None else ImageChops.lighter(mask, part)
        del model, features
        count = _object_count(keys, store, check) if len(prompts) > 1 else int(mask is not None)
    check()
    if mask is None:
        mask = Image.new("L", image.size)
    result = _result(image, mask, count, score, settings)
    if context is not None:
        context.image(result[0], "mask")
        context.save()
    return result
