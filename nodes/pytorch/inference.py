"""Run supported PyTorch image-to-image weights through Spandrel."""

from functools import lru_cache
from pickle import UnpicklingError

from PIL import Image

TILE = 256
OVERLAP = 32


@lru_cache(maxsize=1)
def read_model(path, fingerprint):
    try:
        import torch
        from spandrel import ImageModelDescriptor, ModelLoader, ModelTiling, UnsupportedModelError
    except (ImportError, OSError, RuntimeError) as exc:
        raise ValueError(f"Installe PyTorch et Spandrel dans le .venv (voir README.md). {exc}") from exc

    try:
        if str(path).lower().endswith(".safetensors"):
            from safetensors.torch import load_file
            weights = load_file(str(path), device="cpu")
        else:
            weights = torch.load(path, map_location="cpu", weights_only=True)
    except UnpicklingError as exc:
        raise ValueError("This file could not be read as PyTorch weights.") from exc
    if not isinstance(weights, dict):
        raise ValueError("The file must contain a weight dictionary.")
    try:
        model = ModelLoader().load_from_state_dict(weights)
    except UnsupportedModelError as exc:
        raise ValueError("Spandrel does not recognize this model architecture.") from exc
    if not isinstance(model, ImageModelDescriptor) or (model.input_channels, model.output_channels) != (3, 3):
        raise ValueError("This node requires a three-channel RGB image-to-image model.")
    return torch, model.eval(), model.tiling is ModelTiling.SUPPORTED


def load_model(path, fingerprint, precision="fp32"):
    torch, model, supports_tiling = read_model(path, fingerprint)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if precision not in {"auto", "fp32", "fp16", "bf16"}:
        raise ValueError("Unsupported upscale precision.")
    half = device.type == "cuda" and model.supports_half
    if precision == "auto":
        precision = "fp16" if half else "fp32"
    if precision == "fp16" and not half:
        raise ValueError("Float16 is not supported by this device or model. Choose Auto.")
    if precision == "bf16" and not (device.type == "cuda" and model.supports_bfloat16
                                    and torch.cuda.is_bf16_supported()):
        raise ValueError("BFloat16 is not supported by this device or model. Choose Auto.")
    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]
    # Do not silently use rounded half-precision weights for a later FP32 pass.
    if model.dtype != dtype and model.dtype != torch.float32:
        read_model.cache_clear()
        del model
        torch, model, supports_tiling = read_model(path, fingerprint)
    if model.device != device or model.dtype != dtype:
        try:
            model.to(device=device, dtype=dtype)
        except RuntimeError:
            read_model.cache_clear()
            raise
    return torch, model, device, supports_tiling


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
