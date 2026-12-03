"""Optional Spandrel pre-upscale, with one model resident only during this pass."""
import gc
from pathlib import Path
from math import ceil, log

from app_paths import PROJECT_ROOT
from PIL import Image


ROOT = PROJECT_ROOT / "models"
EXTENSIONS = {".pth", ".pt", ".safetensors"}


def model_path(value):
    candidate = Path(value.strip()).expanduser()
    if not candidate.is_absolute():
        candidate = ROOT / candidate
        if not candidate.is_file():
            candidate = ROOT / "upscale_models" / value.strip()
        if not candidate.resolve().is_relative_to(ROOT.resolve()):
            raise ValueError("Use an upscale-model path inside models/, or an absolute file path.")
    if candidate.suffix.lower() not in EXTENSIONS or not candidate.is_file():
        raise ValueError(f"Upscale model not found: {candidate}")
    return candidate.resolve()


def files():
    result = []
    for folder in ("upscale_models", "upscale"):
        directory = ROOT / folder
        if directory.is_dir():
            result.extend(path.relative_to(ROOT).as_posix() for path in directory.rglob("*")
                          if path.is_file() and path.suffix.lower() in EXTENSIONS)
    return sorted(set(result), key=str.casefold)


def neural_upscale(image, target, filename, checkpoint):
    import torch
    from spandrel import ImageModelDescriptor, ModelLoader, ModelTiling, UnsupportedModelError
    from safetensors.torch import load_file

    path = model_path(filename)
    if path.suffix.lower() == ".safetensors":
        weights = load_file(str(path), device="cpu")
    else:
        weights = torch.load(path, map_location="cpu", weights_only=True)
    try:
        descriptor = ModelLoader().load_from_state_dict(weights)
    except UnsupportedModelError as exc:
        raise ValueError("Spandrel does not recognize this upscale model.") from exc
    del weights
    if not isinstance(descriptor, ImageModelDescriptor) or (descriptor.input_channels, descriptor.output_channels) != (3, 3):
        raise ValueError("Choose a three-channel RGB Spandrel upscale model.")
    if descriptor.tiling is ModelTiling.DISCOURAGED:
        # Such models may have global context; still run their supported full image.
        tile_size = max(image.size)
    else:
        tile_size = 256
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    # Diffusion components are inactive during this separate pre-upscale pass.
    from diffusion import qwen_runtime
    runtime = qwen_runtime()
    for name in ("transformer", "text_encoder", "vae", "vae_encoder"):
        runtime.release(name)
    descriptor.to(device).eval()
    try:
        current = image.convert("RGB")
        scale = descriptor.scale
        if scale < 1:
            raise ValueError("The selected model is not an image upscaler.")
        passes = 1 if scale == 1 else max(1, ceil(log(max(1, target[0] / current.width, target[1] / current.height), scale)))
        pass_index = 0
        while True:
            final = scale == 1 or (current.width * scale >= target[0] and current.height * scale >= target[1])
            size = target if final else (current.width * scale, current.height * scale)
            output = Image.new("RGB", size)
            total = ((current.width + tile_size - 1) // tile_size) * ((current.height + tile_size - 1) // tile_size)
            index = 0
            with torch.inference_mode():
                for top in range(0, current.height, tile_size):
                    for left in range(0, current.width, tile_size):
                        checkpoint()
                        right, bottom = min(current.width, left + tile_size), min(current.height, top + tile_size)
                        x0, y0 = max(0, left - 32), max(0, top - 32)
                        x1, y1 = min(current.width, right + 32), min(current.height, bottom + 32)
                        import numpy as np
                        pixels = torch.from_numpy(np.array(current.crop((x0, y0, x1, y1)))).permute(2, 0, 1).unsqueeze(0)
                        result = descriptor(pixels.to(device=device, dtype=torch.float32).div_(255))
                        if tuple(result.shape) != (1, 3, (y1 - y0) * scale, (x1 - x0) * scale):
                            raise ValueError("Unexpected upscale model output shape.")
                        values = result[0, :, (top - y0) * scale:(bottom - y0) * scale,
                                        (left - x0) * scale:(right - x0) * scale]
                        values = values.float().nan_to_num().clamp_(0, 1).mul_(255).round_().to(torch.uint8)
                        part = Image.fromarray(values.permute(1, 2, 0).contiguous().cpu().numpy())
                        box = (round(left * size[0] / current.width), round(top * size[1] / current.height),
                               round(right * size[0] / current.width), round(bottom * size[1] / current.height))
                        if box[2] > box[0] and box[3] > box[1]:
                            part = part.resize((box[2] - box[0], box[3] - box[1]), Image.Resampling.LANCZOS)
                            output.paste(part, box[:2])
                        index += 1
                        if report := getattr(checkpoint, "report", None):
                            report((pass_index + index / total) / passes)
            current = output
            pass_index += 1
            if final:
                return current
    finally:
        descriptor.to("cpu")
        del descriptor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
