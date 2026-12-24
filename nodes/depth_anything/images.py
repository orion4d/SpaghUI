"""Local single-image inference, with a bounded cache for interactive mask adjustments."""

from hashlib import sha256

import numpy as np
from PIL import Image, ImageChops

from .maps import compute_device, depth_map, mask_lut, weights

# Cache the V2 byte map or DA3 native float plane, never the source, network or GPU tensors.
_cache = {}
_MAX_BYTES = 16 * 1024**2


def _v2_model(width):
    from .backbone import VARIANTS
    from transformers import DepthAnythingConfig, DepthAnythingForDepthEstimation, Dinov2Config

    taps, channels, fusion = VARIANTS[width]
    encoder = Dinov2Config(
        hidden_size=width, image_size=518, patch_size=14, num_attention_heads=width // 64,
        num_hidden_layers=taps[-1] + 1, use_swiglu_ffn=width == 1536,
        out_indices=[i + 1 for i in taps], reshape_hidden_states=False,
    )
    return DepthAnythingForDepthEstimation(DepthAnythingConfig(
        backbone_config=encoder, patch_size=14, reassemble_hidden_size=width,
        neck_hidden_sizes=list(channels), fusion_hidden_size=fusion, head_hidden_size=32,
    ))


def _v2(image, path, resolution, device, check):
    import torch
    from safetensors import SafetensorError
    from .backbone import Encoder, Head
    from .checkpoints import read_state, width_of
    from torch.nn import functional as F

    # Match the HF DPT minimal-resize convention and the ControlNet V2 preprocessor.
    scale = min((resolution / n for n in image.size), key=lambda s: abs(s - 1))
    scale = min(scale, 2 * resolution / max(image.size))
    size = tuple(max(14, round(n * scale / 14) * 14) for n in image.size)
    with torch.inference_mode():
        try:
            state = read_state(path)
            native = "pretrained.cls_token" in state
            key = "pretrained.cls_token" if native else "backbone.embeddings.cls_token"
            width = width_of(state, key, "Depth Anything V2")
            with torch.device("meta"):
                if native:
                    net = torch.nn.Module()
                    net.pretrained = Encoder(width)
                    net.depth_head = Head(width)
                else:
                    net = _v2_model(width)
            net.load_state_dict(state, strict=True, assign=True)
        except (SafetensorError, RuntimeError) as exc:
            raise ValueError(f"Incompatible Depth Anything V2 checkpoint: {path.name}.") from exc
        del state
        check()
        pixels = torch.from_numpy(np.array(image.resize(size, Image.Resampling.BICUBIC))).float().div_(255)
        pixels.sub_(torch.tensor([.485, .456, .406])).div_(torch.tensor([.229, .224, .225]))
        rgb = pixels.permute(2, 0, 1).unsqueeze(0).to(device)
        net.eval().to(device=device, dtype=torch.float32)
        if native:
            logits = net.depth_head(net.pretrained(rgb, check), check)
            # Metric V2 has the same tensor shapes as relative V2. Convert
            # distance to near-bright disparity before normalizing the map.
            metric = any(tag in path.stem.lower() for tag in ("metric", "hypersim", "vkitti"))
            prediction = logits.sigmoid().clamp_min(1e-6).reciprocal() if metric else logits.relu()
        else:
            prediction = net(pixel_values=rgb).predicted_depth
        del net
        check()
        return F.interpolate(prediction[:, None].cpu(), size=image.size[::-1],
                             mode="bicubic", align_corners=False)[0, 0].numpy()


def _signature(file):
    stat = file.stat()
    return file, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _normalize(values, *, percentile=False):
    if percentile:
        # A regular stride can skip entire columns and miss narrow objects.
        lo, hi = np.percentile(values, (1, 99))
        if hi <= lo:
            return _normalize(values)
    else:
        lo, hi = values.min(), values.max()
    if not np.isfinite((lo, hi)).all():
        raise ValueError("Non-finite depth values.")
    grey = np.subtract(values, float(lo), dtype=np.float32)
    grey *= 255. / max(float(hi) - float(lo), 1e-8)
    np.clip(grey, 0, 255, out=grey)
    return Image.fromarray(np.rint(grey, out=grey).astype(np.uint8))


def _prediction(name, rgb, file, resolution, device, check, resize_by, exposure):
    key = None
    if rgb.width * rgb.height <= _MAX_BYTES:
        key = _signature(file), resolution, device, resize_by, exposure, rgb.size, sha256(rgb.tobytes()).digest()
        entry = _cache.get(name)
        if entry and entry[0] == key:
            return entry[1]

    if name == "Depth Anything V2":
        result = _normalize(_v2(rgb, file, resolution, device, check))
    else:
        from .da3 import predict
        result = predict(rgb, file, resolution, device, check, resize_by, exposure)
        result.setflags(write=False)
    check()
    if key is not None and _signature(file) == key[0]:
        _cache[name] = key, result
    return result


def _maps(prediction, size, scale, auto):
    if isinstance(prediction, Image.Image):
        return prediction, prediction
    import cv2

    # Resize distance first. Inverting before interpolation distorts boundaries.
    distance = cv2.resize(prediction, size, interpolation=cv2.INTER_LINEAR)
    if scale == "inverse":
        grey = _normalize(np.reciprocal(distance))
        return grey, grey
    grey = _normalize(-distance, percentile=scale == "percentile")
    # Auto detection always measures the original inverse-depth distribution.
    return grey, _normalize(np.reciprocal(distance)) if auto else grey


def _render(rgb, grey, black, white, gamma, edges, invert):
    if edges:
        from .foreground import _guided
        aligned = _guided(rgb, grey, radius=max(2, min(32, round(min(grey.size) / 60))))
        grey = Image.blend(grey, aligned, edges / 100)
    if (black, white, gamma) != (0, 100, 1):
        values = (np.arange(256) * (100 / 255) - black) / (white - black)
        table = 255 * np.clip(values, 0, 1) ** (1 / gamma)
        grey = grey.point(table.round().astype(np.uint8).tolist())
    return depth_map(grey, invert)


def estimate(name, image, path, resolution, device, resize_by, exposure, scale,
             black, white, gamma, edges, invert_depth, mode, minimum, maximum, softness, invert_mask, *, check):
    check()
    if black >= white:
        raise ValueError("Depth black must be below Depth white.")
    lut = mask_lut(minimum, maximum, softness, invert_mask) if mode == "range" else None
    file = weights(path)
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    prediction = _prediction(name, rgb, file, int(resolution), compute_device(device), check, resize_by, exposure)
    check()
    grey, mask_depth = _maps(prediction, rgb.size, scale, lut is None)
    if lut is None:
        from .foreground import foreground
        mask = foreground(rgb, mask_depth, softness, invert_mask)
    else:
        mask = mask_depth.point(lut)
    check()
    out = _render(rgb, grey, black, white, gamma, edges, invert_depth)
    cutout = image.convert("RGBA")
    cutout.putalpha(ImageChops.multiply(cutout.getchannel("A"), mask))
    return out, mask, cutout, image.width, image.height
