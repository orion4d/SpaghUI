"""ImageSR output-space tiling with a CPU accumulator and 25% overlap."""
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .tiling import boundary_aware_window, tile_positions


def assemble(image, factor, predict, checkpoint):
    tile = 1024
    side = tile // factor
    stride = side * 3 // 4
    width, height = image.width * factor, image.height * factor
    cols = tile_positions(image.width, side, stride)
    rows = tile_positions(image.height, side, stride)
    report = getattr(checkpoint, "report", None)
    # Keep full-resolution intermediates off the GPU, even for 40 MP artwork.
    accum = np.zeros((height, width, 3), dtype=np.float32)
    weights = np.zeros((height, width, 1), dtype=np.float32)
    for row, y in enumerate(rows):
        for col, x in enumerate(cols):
            checkpoint()
            crop = image.crop((x, y, min(image.width, x + side), min(image.height, y + side)))
            pixels = torch.from_numpy(np.array(crop.convert("RGB"))).permute(2, 0, 1)[None].float() / 255
            if crop.size != (side, side):
                pixels = F.pad(pixels, (0, side - crop.width, 0, side - crop.height), mode="replicate")
            if factor != 1:
                pixels = F.interpolate(pixels, size=(tile, tile), mode="bicubic", align_corners=False).clamp_(0, 1)
            patch = predict(pixels)[0].permute(1, 2, 0).float().cpu().numpy()
            window = boundary_aware_window(
                tile, tile, top=row == 0, bottom=row == len(rows) - 1,
                left=col == 0, right=col == len(cols) - 1, device=torch.device("cpu"),
            ).numpy()[:, :, None]
            h, w = crop.height * factor, crop.width * factor
            top, left = y * factor, x * factor
            region = np.s_[top:top + h, left:left + w]
            accum[region] += patch[:h, :w] * window[:h, :w]
            weights[region] += window[:h, :w]
            if report:
                report((row * len(cols) + col + 1) / (len(cols) * len(rows)))
    checkpoint()
    accum /= np.maximum(weights, 1e-6, out=weights)
    del weights
    np.clip(accum, 0, 1, out=accum)
    accum *= 255
    output = Image.fromarray(np.rint(accum, out=accum).astype(np.uint8))
    alpha = image.convert("RGBA").getchannel("A") if image.has_transparency_data else None
    output.putalpha(alpha.resize(output.size, Image.Resampling.LANCZOS) if alpha is not None else 255)
    return output
