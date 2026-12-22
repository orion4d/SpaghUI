"""SegFormer B5 portrait masks. Use the local Model Manager checkpoint only."""

from hashlib import sha256

from PIL import Image, ImageChops, ImageFilter, ImageOps

from nodes.segmentation_common import device_for, mask_channel, mask_preview, model_rgb
from utility_fields import choice, flag, number, slot, text, utility


WEIGHTS = "segmentation/segformer_face_parsing.safetensors"
# Class order of jonathandinu/face-parsing.
PARTS = ("background", "skin", "nose", "glasses", "left eye", "right eye", "left brow",
         "right brow", "left ear", "right ear", "mouth", "upper lip", "lower lip",
         "hair", "hat", "earring", "necklace", "neck", "clothes")

_last = None
_outer = frozenset(("hair", "hat", "neck", "necklace", "clothes"))


def _predict(path, resized, device, check):
    import numpy as np
    import torch
    from safetensors import SafetensorError
    from safetensors.torch import load_file
    from transformers import SegformerConfig, SegformerForSemanticSegmentation

    config = SegformerConfig(num_labels=len(PARTS), hidden_sizes=[64, 128, 320, 512],
                             depths=[3, 6, 40, 3], decoder_hidden_size=768)
    with torch.inference_mode():
        try:
            # Transformers converts the original v4 SegFormer layer names to the installed layout.
            model, info = SegformerForSemanticSegmentation.from_pretrained(
                None, config=config, state_dict=load_file(str(path), device="cpu"),
                local_files_only=True, output_loading_info=True,
            )
        except (SafetensorError, RuntimeError, ValueError) as exc:
            raise ValueError("Select the SegFormer Face Parsing B5 checkpoint from Models.") from exc
        if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError("The weights do not match SegFormer Face Parsing B5 from Models.")
        check()
        pixels = torch.from_numpy(np.array(resized)).float().div_(255)
        pixels.sub_(torch.tensor([.485, .456, .406])).div_(torch.tensor([.229, .224, .225]))
        batch = pixels.permute(2, 0, 1).unsqueeze(0).to(device)
        logits = model.eval().to(device)(pixel_values=batch).logits.cpu()
        if not torch.isfinite(logits).all():
            raise ValueError("SegFormer returned non-finite class scores.")
        return logits


def _signature(path):
    stat = path.stat()
    return path, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _labels(rgb, path, device, check):
    import torch
    from torch.nn import functional as F

    global _last
    small = rgb.resize((512, 512), Image.Resampling.BILINEAR)
    key = _signature(path), device, rgb.size, sha256(small.tobytes()).digest()
    cached = _last or ()
    for saved_key, result in cached:
        if saved_key == key:
            return result

    logits = _predict(path, small, device, check)
    # Match bilinear logit interpolation followed by argmax, without keeping
    # nineteen full-resolution float planes in RAM on large photographs.
    labels = torch.zeros(rgb.size[::-1], dtype=torch.uint8)
    best = None
    for i, channel in enumerate(logits.split(1, dim=1)):
        check()
        score = F.interpolate(channel, size=labels.shape, mode="bilinear", align_corners=False)[0, 0]
        if best is None:
            best = score
        else:
            labels.masked_fill_(score > best, i)
            torch.maximum(best, score, out=best)
    result = Image.fromarray(labels.numpy())
    check()
    if rgb.width * rgb.height <= 16 * 1024**2 and _signature(path) == key[0]:
        # A guided portrait can use one close-up and one full-frame map.
        _last = ((key, result),) + cached[:1]
    return result


def _face_box(guide, size):
    """Keep context around the guide, shifting the crop at image edges."""
    if guide.size != size:
        raise ValueError("Face region and Image must have the same dimensions.")
    bounds = mask_channel(guide).getbbox()
    if not bounds:
        return None
    left, top, right, bottom = bounds
    extent = max(right - left, bottom - top)
    side = max(extent, min(2 * extent, *size))
    w, h = min(side, size[0]), min(side, size[1])
    x = max(0, min((left + right - w) // 2, size[0] - w))
    y = max(0, min((top + bottom - h) // 2, size[1] - h))
    return x, y, x + w, y + h


def _other_people(labels, guide):
    """Return a rejection mask when the guide covers only some visible faces."""
    import cv2
    import numpy as np

    # Only the ownership calculation runs on this bounded grid. Preserve the
    # original class boundaries and never modify a cached prediction in place.
    scale = min(1., 1024 / max(labels.size))
    size = tuple(max(1, round(n * scale)) for n in labels.size)
    small = np.asarray(labels.resize(size, Image.Resampling.NEAREST))
    core = ((small >= 1) & (small <= 7)).astype(np.uint8)  # skin through brows
    count, ids, stats, _ = cv2.connectedComponentsWithStats(core)
    if count <= 2:
        return None
    guided = np.zeros(count, dtype=bool)
    guided[ids[np.asarray(guide.resize(size, Image.Resampling.NEAREST)) != 0]] = True
    guided[0] = False
    if not guided.any():
        return None
    areas = stats[:, cv2.CC_STAT_AREA]
    # Ignore tiny islands split off from a face by glasses or hair.
    other = ~guided & (areas >= max(8, areas[guided].max() // 10))
    other[0] = False
    if not other.any():
        return None

    # A separate silhouette belongs to its own face even if a sleeve comes
    # closer to the selected face. Split by distance only for ambiguous areas.
    n, bodies = cv2.connectedComponents((small != 0).astype(np.uint8))
    owner = np.zeros(n, dtype=np.uint8)
    owner[bodies[guided[ids]]] |= 1
    owner[bodies[other[ids]]] |= 2

    def distance(seeds):
        return cv2.distanceTransform((~seeds[ids]).astype(np.uint8), cv2.DIST_L2, 5)

    reject = distance(other) < distance(guided)
    reject[owner[bodies] == 1] = False
    reject[owner[bodies] == 2] = True
    return Image.fromarray(reject).resize(labels.size, Image.Resampling.NEAREST)


def _guided_labels(image, box, file, device, selected, check, guide):
    """Keep close-up facial detail and extend the same subject beyond the crop."""
    import cv2
    import numpy as np

    close = _labels(model_rgb(image.crop(box)), file, device, check)
    rejected = _other_people(close, guide.crop(box))
    if rejected is not None:
        close = close.copy()
        close.paste(0, mask=rejected)
    if box == (0, 0, *image.size):
        return close
    if "background" not in selected and not _outer.intersection(selected):
        labels = Image.new("L", image.size)
        labels.paste(close, box)
        return labels

    check()
    wide = _labels(model_rgb(image), file, device, check)
    rejected = _other_people(wide, guide)
    outer = np.array([i if name in _outer else 0 for i, name in enumerate(PARTS)], dtype=np.uint8)
    local = np.asarray(close)
    if rejected is not None:
        wide = wide.copy()
        wide.paste(0, mask=rejected)
        # A neighbour's face may be outside the crop, with a shoulder inside.
        # Only the outer classes use this second pass; keep facial detail fixed.
        local = local.copy()
        local[np.asarray(rejected.crop(box)) & (outer[local] != 0)] = 0
    frame = np.asarray(wide)
    left, top, right, bottom = box
    band = max(3, min(close.size) // 16)
    x0, y0, x1, y1 = guide.getbbox()
    # Follow the full silhouette across class boundaries, e.g. neck to clothes.
    # Also admit disconnected accessories just past a crop edge in line with
    # the guide. Never take every occurrence of a class in the photograph.
    count, components = cv2.connectedComponents((frame != 0).astype(np.uint8))
    keep = np.zeros(count, dtype=bool)
    roi = components[top:bottom, left:right]
    keep[roi[(local == frame[top:bottom, left:right]) & (local != 0)]] = True
    keep[components[max(0, top - band):bottom + band, x0:x1]] = True
    keep[components[y0:y1, max(0, left - band):right + band]] = True

    # A lock of hair can cross a corner, outside both guide projections.
    # Match the inside and outside strips even with no shared boundary pixel.
    def extend(inside, outside):
        if outside.size:
            columns = (outer[inside] != 0).any(axis=0)
            keep[outside[:, columns]] = True

    extend(local[:band], components[max(0, top - band):top, left:right])
    extend(local[-band:], components[bottom:bottom + band, left:right])
    extend(local[:, :band].T, components[top:bottom, max(0, left - band):left].T)
    extend(local[:, -band:].T, components[top:bottom, right:right + band].T)
    keep[0] = False
    check()
    result = outer[frame]
    result[~keep[components]] = 0
    del roi, components
    # Only fill background gaps in the overlap strip. In the interior, trust
    # the close-up even for background. Every button uses the same class map.
    crop = result[top:bottom, left:right]
    copy = local != 0
    copy[band:-band, band:-band] = True
    np.copyto(crop, local, where=copy)
    return Image.fromarray(result)


def _parse(image, path, device, parts, grow, feather, invert, region=None, *, checkpoint):
    checkpoint()
    selected = {word.strip().lower() for word in parts.split(",") if word.strip()}
    unknown = selected.difference(PARTS)
    if unknown:
        raise ValueError("Unknown face part. Choose from the buttons or use " + ", ".join(PARTS) + ".")
    guide = mask_channel(region) if region is not None else None
    box = _face_box(guide, image.size) if guide is not None else None
    if not selected or len(selected) == len(PARTS) or (guide is not None and box is None):
        # Clear, All and an empty guide need neither weights nor a device.
        mask = Image.new("L", image.size, 255 if "background" in selected else 0)
    else:
        from model_paths import resolve_model

        file = resolve_model("diffusion_models", path)
        if file.suffix.lower() != ".safetensors" or not file.is_file():
            raise ValueError("Download SegFormer Face Parsing B5 in Models and check the Weights field.")
        device = device_for(device, 2)
        if guide is None:
            labels = _labels(model_rgb(image), file, device, checkpoint)
        else:
            labels = _guided_labels(image, box, file, device, selected, checkpoint, guide)
        lut = [255 if name in selected else 0 for name in PARTS]
        mask = labels.point(lut + [0] * (256 - len(lut)))
    if grow:
        import cv2
        import numpy as np

        side = 2 * abs(grow) + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))
        morph = cv2.dilate if grow > 0 else cv2.erode
        mask = Image.fromarray(morph(np.asarray(mask), kernel))
    if feather:
        mask = mask.filter(ImageFilter.GaussianBlur(feather))
    if invert:
        mask = ImageOps.invert(mask)
    checkpoint()
    cutout = image.convert("RGBA")
    mask = ImageChops.multiply(cutout.getchannel("A"), mask)
    cutout.putalpha(mask)
    preview = mask_preview(image, mask, (35, 229, 182), .45)
    return mask, cutout, preview, image.width, image.height


NODES = {
    "segformer_face_parsing": utility(
        "SegFormer Face Parsing · Experimental", "Segmentation", _parse, (
            slot("image", "Image", "image"),
            text("path", "Weights", WEIGHTS, socket=False, maximum=4096),
            choice("device", "Device", "auto", (("auto", "Auto"), ("cuda", "CUDA"), ("cpu", "CPU"))),
            text("parts", "Parts", "skin, nose", maximum=512, accepts_number=False),
            number("grow", "Grow / shrink (px)", 0, minimum=-32, maximum=32, step=1),
            number("feather", "Feather (px)", 1, minimum=0, maximum=32, step=.5),
            flag("invert_mask", "Invert mask", socket=False),
            slot("region", "Face region", "image", optional=True),
        ), (
            ("out", "Mask", "image"), ("cutout", "Cutout", "image"), ("preview", "Preview", "image"),
            ("width", "Width", "number"), ("height", "Height", "number"),
        ),
        category="Image", icon="◉", uses_checkpoint=True, volatile=True,
        description="Experimental. For a small face, connect a same-size mask to Face region. "
                    "The mask frames one crop with context. Results return at the original size. "
                    "An empty region is all background. Without a mask the full photo is used. "
                    "Skin selects facial skin only. Retouch includes the nose. "
                    "Select parts with the buttons or a comma-separated list. "
                    "Without a guide, matching parts across faces are grouped. Negative growth shrinks the mask.",
    )
}
