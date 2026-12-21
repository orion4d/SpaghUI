"""One subject per image, ViTPose Base Simple to an OpenPose body map."""

from bisect import bisect_right
from colorsys import hsv_to_rgb
from math import atan2, degrees, hypot
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .weights import load


# OpenPose body order. Slot 17 in the source is the added neck.
_COCO_TO_BODY = (0, 17, 6, 8, 10, 5, 7, 9, 12, 14, 16, 11, 13, 15, 2, 1, 4, 3)
_EDGES = (
    (1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7),
    (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13),
    (1, 0), (0, 14), (14, 16), (0, 15), (15, 17),
)
_COLORS = [tuple(round(c * 255) for c in hsv_to_rgb(i / 18, 1, 1)) for i in range(18)]


def _model():
    from transformers import VitPoseBackboneConfig, VitPoseConfig, VitPoseForPoseEstimation

    # usyd-community/vitpose-base-simple. The bare top-level config would
    # select stage 4, but the released COCO weights require stage 12.
    backbone = VitPoseBackboneConfig(part_features=0, out_indices=[12])
    return VitPoseForPoseEstimation(
        VitPoseConfig(backbone_config=backbone, num_labels=17, use_simple_decoder=True, scale_factor=4)
    )


def _load(path):
    return load(path, _model, "ViTPose Base Simple")


def _draw(size, coords, scores):
    width, height = size
    points = {}
    for i, ((x, y), confidence) in enumerate(zip(coords, scores)):
        if np.isfinite(confidence) and confidence >= .3 and 0 <= x < width and 0 <= y < height:
            points[i] = (int(x), int(y))
    if 5 in points and 6 in points:
        points[17] = tuple((a + b) // 2 for a, b in zip(points[5], points[6]))
    body = [points.get(i) for i in _COCO_TO_BODY]
    if len(points) < 3 or not any(body[a] and body[b] for a, b in _EDGES[:13]):
        raise ValueError("No clear body pose found. Crop the image around one person with visible shoulders and limbs.")

    # Xinsir Union SDXL OpenPose convention. Joint diameter varies with
    # resolution and limb colors use 60% of the joint palette.
    radius = 4 * (1 + bisect_right((500, 1000, 2000, 3000, 4000, 5000), max(size)))
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    for (a, b), rgb in zip(_EDGES, _COLORS):
        if body[a] is None or body[b] is None:
            continue
        x, y = body[a]
        u, v = body[b]
        center = ((x + u) // 2, (y + v) // 2)
        axes = (int(hypot(u - x, v - y) / 2), radius)
        angle = degrees(atan2(v - y, u - x))
        cv2.ellipse(canvas, center, axes, angle, 0, 360, tuple(c * 3 // 5 for c in rgb), -1)
    for xy, rgb in zip(body, _COLORS):
        if xy is not None:
            cv2.circle(canvas, xy, radius, rgb, -1)
    return Image.fromarray(canvas)


def pose(image: Image.Image, path: Path, check) -> Image.Image:
    """Use the whole frame as the subject box and preserve input coordinates."""
    check()
    import torch
    from transformers import VitPoseImageProcessorPil

    # A single 192 × 256 crop runs on CPU, leaving CUDA available to SDXL.
    processor = VitPoseImageProcessorPil()
    boxes = [[[0, 0, image.width, image.height]]]
    with torch.inference_mode():
        model = _load(Path(path))
        check()
        inputs = processor(images=image.convert("RGB"), boxes=boxes, return_tensors="pt")
        output = model(**inputs)
        check()
        if not torch.isfinite(output.heatmaps).all():
            raise ValueError("Invalid pose heatmaps. Check the ViTPose weights.")
        person = processor.post_process_pose_estimation(output, boxes=boxes)[0][0]
        return _draw(image.size, person["keypoints"].numpy(), person["scores"].numpy())
