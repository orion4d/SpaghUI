"""Run supported PyTorch image-to-image weights through Spandrel."""

from functools import lru_cache
from pickle import UnpicklingError

from PIL import Image

TILE = 256
OVERLAP = 32


@lru_cache(maxsize=1)
def load_model(path, fingerprint):
    try:
        import torch
        from spandrel import ImageModelDescriptor, ModelLoader, ModelTiling, UnsupportedModelError
    except (ImportError, OSError, RuntimeError) as exc:
        raise ValueError(f"Installe PyTorch et Spandrel dans le .venv (voir README.md). {exc}") from exc

    try:
        weights = torch.load(path, map_location="cpu", weights_only=True)
    except UnpicklingError as exc:
        raise ValueError("This .pth file could not be read as PyTorch weights.") from exc
    if not isinstance(weights, dict):
        raise ValueError("The .pth file must contain a weight dictionary.")
    try:
        model = ModelLoader().load_from_state_dict(weights)
    except UnsupportedModelError as exc:
        raise ValueError("Spandrel does not recognize this model architecture.") from exc
    if not isinstance(model, ImageModelDescriptor) or (model.input_channels, model.output_channels) != (3, 3):
        raise ValueError("This node requires a three-channel RGB image-to-image model.")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    return torch, model, device, model.tiling is ModelTiling.SUPPORTED


def upscale(image, path, fingerprint):
    torch, model, device, supports_tiling = load_model(path, fingerprint)
    scale = model.scale
    width, height = image.size
    size = (width * scale, height * scale)
    if min(size) <= 0 or size[0] * size[1] > 24_000_000:
        raise ValueError("Output exceeds 24 megapixels. Reduce the input dimensions.")
    source = image.convert("RGB")
    output = Image.new("RGB", size)
    step = TILE if supports_tiling else max(width, height)
    with torch.inference_mode():
        for top in range(0, height, step):
            for left in range(0, width, step):
                right = min(left + step, width)
                bottom = min(top + step, height)
                x0, y0 = max(0, left - OVERLAP), max(0, top - OVERLAP)
                x1, y1 = min(width, right + OVERLAP), min(height, bottom + OVERLAP)
                pixels = bytearray(source.crop((x0, y0, x1, y1)).tobytes())
                tile = torch.frombuffer(pixels, dtype=torch.uint8).reshape(y1 - y0, x1 - x0, 3)
                tile = tile.permute(2, 0, 1).unsqueeze(0).contiguous()
                tile = tile.to(device=device, dtype=torch.float32).div_(255)
                result = model(tile)
                if tuple(result.shape) != (1, 3, (y1 - y0) * scale, (x1 - x0) * scale):
                    raise ValueError("Unexpected model output dimensions.")
                rows = slice((top - y0) * scale, (bottom - y0) * scale)
                columns = slice((left - x0) * scale, (right - x0) * scale)
                center = result[0, :, rows, columns]
                packed = center.nan_to_num().clamp_(0, 1).mul_(255).round_().to(torch.uint8)
                packed = packed.permute(1, 2, 0).contiguous().cpu().numpy().tobytes()
                part = Image.frombytes("RGB", ((right - left) * scale, (bottom - top) * scale), packed)
                output.paste(part, (left * scale, top * scale))
    output.putalpha(image.getchannel("A").resize(size, Image.Resampling.BILINEAR))
    return output
