"""Offline Depth Anything V2 Small and UPerNet ConvNeXt Base control maps."""

from pathlib import Path

import numpy as np
from PIL import Image

from .weights import load as _load


# ADE20K class IDs 0..149 in RGB, as used by OpenMMLab MMSegmentation
# (mmseg/datasets/ade.py) and the original ControlNet Uniformer annotator.
_PALETTE = bytes.fromhex("""
    787878 b47878 06e6e6 503232 04c803 787850 8c8c8c cc05ff e6e6e6 04fa07
    e005ff ebff07 96053d 787846 08ff33 ff0652 8fff8c ccff04 ff3307 cc4603
    0066c8 3de6fa ff0633 0b66ff ff0747 ff09e0 0907e6 dcdcdc ff095c 7009ff
    08ffd6 07ffe0 ffb806 0aff47 ff290a 07ffff e0ff08 6608ff ff3d06 ffc207
    ff7a08 00ff14 ff0829 ff0599 0633ff eb0cff a09614 00a3ff 8c8c8c fa0a0f
    14ff00 1fff00 ff1f00 ffe000 99ff00 0000ff ff4700 00ebff 00adff 1f00ff
    0bc8c8 ff5200 00fff5 003dff 00ff70 00ff85 ff0000 ffa300 ff6600 c2ff00
    008fff 33ff00 0052ff 00ff29 00ffad 0a00ff adff00 00ff99 ff5c00 ff00ff
    ff00f5 ff0066 ffad00 ff0014 ffb8b8 001fff 00ff3d 0047ff ff00cc 00ffc2
    00ff52 000aff 0070ff 3300ff 00c2ff 007aff 00ffa3 ff9900 00ff0a ff7000
    8fff00 5200ff a3ff00 ffeb00 08b8aa 8500ff 00ff5c b800ff ff001f 00b8ff
    00d6ff ff0070 5cff00 00e0ff 70e0ff 46b8a0 a300ff 9900ff 47ff00 ff00a3
    ffcc00 ff008f 00ffeb 85ff00 ff00eb f500ff ff007a fff500 0abed4 d6ff00
    00ccff 1400ff ffff00 0099ff 0029ff 00ffcc 2900ff 29ff00 ad00ff 00f5ff
    4700ff 7a00ff 00ffb8 005cff b8ff00 0085ff ffd600 19c2c2 66ff00 5c00ff
""")


def _depth_model():
    from transformers import DepthAnythingConfig, DepthAnythingForDepthEstimation, Dinov2Config

    # The V2 checkpoint taps four stages, unlike the default last four layers.
    backbone = Dinov2Config(
        hidden_size=384, image_size=518, patch_size=14, num_attention_heads=6,
        out_indices=[3, 6, 9, 12], reshape_hidden_states=False,
    )
    return DepthAnythingForDepthEstimation(DepthAnythingConfig(
        backbone_config=backbone, patch_size=14, reassemble_hidden_size=384,
        neck_hidden_sizes=[48, 96, 192, 384], fusion_hidden_size=64, head_hidden_size=32,
    ))


def _segmentation_model():
    from transformers import ConvNextConfig, UperNetConfig, UperNetForSemanticSegmentation

    backbone = ConvNextConfig(
        depths=[3, 3, 27, 3], hidden_sizes=[128, 256, 512, 1024],
        out_indices=[1, 2, 3, 4], layer_norm_eps=1e-12,
    )
    return UperNetForSemanticSegmentation(UperNetConfig(
        backbone_config=backbone, num_labels=150, hidden_size=512,
        auxiliary_in_channels=512, auxiliary_channels=256,
    ))


def _depth_size(size):
    # DPT scales the dimension closest to 518 and rounds to patch boundaries.
    # Limit very wide panoramas so attention memory stays bounded.
    factor = min((518 / side for side in size), key=lambda scale: abs(scale - 1))
    factor = min(factor, 1036 / max(size))
    return tuple(max(14, round(side * factor / 14) * 14) for side in size)


def _pixels(image, size, resample):
    import torch

    rgb = image.convert("RGB").resize(size, resample)
    pixels = torch.from_numpy(np.array(rgb)).float().div_(255)
    pixels.sub_(torch.tensor([.485, .456, .406])).div_(torch.tensor([.229, .224, .225]))
    return pixels.permute(2, 0, 1).unsqueeze(0)


def _device():
    import torch

    # These are independent one-shot image encoders. Keep a CPU path for
    # graphs already retaining other networks on the GPU.
    if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 2 * 1024**3:
        return "cuda"
    return "cpu"


def depth(image: Image.Image, path: Path, check) -> Image.Image:
    """Relative depth, with near objects encoded as lighter values."""
    check()
    import torch
    from torch.nn import functional as F

    with torch.inference_mode():
        model = _load(path, _depth_model, "Depth Anything V2 Small")
        pixels = _pixels(image, _depth_size(image.size), Image.Resampling.BICUBIC)
        check()
        device = _device()
        prediction = model.to(device)(pixel_values=pixels.to(device)).predicted_depth
        del model
        check()
        prediction = F.interpolate(prediction[:, None].cpu(), size=(image.height, image.width),
                                   mode="bicubic", align_corners=False)[0, 0]
        lo, hi = torch.aminmax(prediction)
        if not (torch.isfinite(lo) and torch.isfinite(hi)):
            raise ValueError("Depth Anything returned non-finite depth values.")
        grey = (prediction - lo) * (255 / (hi - lo).clamp_min(1e-8))
        return Image.fromarray(grey.round().clamp_(0, 255).byte().numpy()).convert("RGB")


def _labels(logits, size, check):
    """Resize logits before argmax. Avoid a 150-channel full-size image."""
    import torch
    from torch.nn import functional as F

    width, height = size
    labels = np.empty((height, width), dtype=np.uint8)
    rows = max(1, 65536 // width)
    x = (torch.arange(width, device=logits.device) + .5) * (2 / width) - 1
    y = (torch.arange(height, device=logits.device) + .5) * (2 / height) - 1
    for start in range(0, height, rows):
        check()
        top, left = torch.meshgrid(y[start:start + rows], x, indexing="ij")
        grid = torch.stack((left, top), dim=-1)[None]
        scores = F.grid_sample(logits, grid, padding_mode="border", align_corners=False)
        peak, indices = scores[0].max(dim=0)
        if not torch.isfinite(peak).all():
            raise ValueError("UPerNet returned non-finite class scores.")
        labels[start:start + rows] = indices.byte().cpu().numpy()
    result = Image.fromarray(labels)
    result.putpalette(_PALETTE)
    return result.convert("RGB")


def segmentation(image: Image.Image, path: Path, check) -> Image.Image:
    """Semantic classes in the 150-color ADE20K palette."""
    check()
    import torch

    with torch.inference_mode():
        model = _load(path, _segmentation_model, "UPerNet ConvNeXt Base")
        model.auxiliary_head = None  # Training loss only, unused at inference.
        pixels = _pixels(image, (512, 512), Image.Resampling.BILINEAR)
        check()
        device = _device()
        logits = model.to(device)(pixel_values=pixels.to(device)).logits
        del model
        return _labels(logits, image.size, check)
