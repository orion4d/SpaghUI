"""Verify dependencies and bundled nodes without loading or downloading model weights."""
import argparse
import importlib
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args()
    modules = ["PIL", "numpy", "cv2", "scipy", "tifffile", "imagecodecs", "psutil",
               "regex", "reedsolo", "soundfile", "Crypto", "pydub", "segno", "png",
               "aztec_code_generator", "zxingcpp", "argon2", "cryptography", "pytesseract", "fpdf"]
    if sys.version_info >= (3, 13):
        modules.append("audioop")
    modules += ["torch", "torchvision", "diffusers", "transformers", "accelerate",
                "safetensors", "comfy_kitchen", "timm", "einops", "spandrel", "kornia", "ollama", "mcp.server"]
    failed = []
    for name in modules:
        try:
            importlib.import_module(name)
        except Exception as exc:
            failed.append(f"{name}: {type(exc).__name__}: {exc}")
    if failed:
        print("Dependency failures:\n" + "\n".join(failed))
        return 1
    import spaghui_app
    from nodes import discover
    catalog = discover()
    assert len(catalog) >= 300, f"Some bundled nodes did not load ({len(catalog)})."
    for name in ("klein_text_encode", "qwen21_text_encode", "ksampler", "source", "save_image"):
        assert name in catalog, f"Missing node: {name}"
    import torch
    if args.require_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Update the NVIDIA driver or install with -Mode cpu.")
    if torch.cuda.is_available() and args.require_cuda:
        x = torch.ones(8, device="cuda")
        assert (x + x).sum().item() == 16
        print(f"GPU: {torch.cuda.get_device_name(0)} / CUDA {torch.version.cuda}")
    print(f"PyTorch: {torch.__version__}")
    from diffusers import Flux2KleinPipeline, Flux2Transformer2DModel, QwenImage21Pipeline, AutoencoderKLQwenImage21, ZImageTransformer2DModel
    from transformers import Qwen3ForCausalLM, Qwen3VLForConditionalGeneration, Qwen3_5Model
    if args.require_cuda:
        from diffusion.convrot import ConvRotLinear
        layer = ConvRotLinear(torch.ones(64, 256, device="cuda", dtype=torch.int8),
                              torch.ones(64, device="cuda", dtype=torch.float32), None, 256)
        with torch.inference_mode():
            result = layer(torch.zeros(16, 256, device="cuda", dtype=torch.bfloat16))
            assert torch.isfinite(result).all() and result.shape == (16, 64)
        print("CUDA INT8 ConvRot kernel: OK")
    print(f"OK: {len(modules)} imports, {len(catalog)} node types and diffusion architectures.")
    missing = [name for name in ("ffmpeg", "ffprobe", "tesseract", "ollama") if not shutil.which(name)]
    if missing:
        print("Optional external programs not on PATH: " + ", ".join(missing))
    return 0

if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Installation check failed: {exc}")
        raise SystemExit(1)
