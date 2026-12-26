"""Opt-in CUDA render checks. No network, user media or model downloads.

Run python -B scripts/test_vision_gpu.py --help for the available cases.
Each invocation runs one model so the process releases its GPU memory on exit.
The ernie-mini case uses synthetic weights and checks latents, not a full render.
"""
import argparse
import os
from pathlib import Path
import sys
import time

from PIL import Image, ImageChops, ImageDraw
import torch

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

import spaghui_app
from graph_values import Series
from nodes import depth_anything as depth, kandinsky_imagesr as sr

CASES = {
    "ernie-mini": None,
    "depth-v2": "diffusion_models/" + depth.V2,
    "depth-v3": "diffusion_models/" + depth.V3,
    "depth-video": "diffusion_models/" + depth.VIDEO,
    "birefnet": "BiRefNet/BiRefNet-general.safetensors",
    "kandinsky": "diffusion_models/" + sr.MODEL,
}


def sample():
    image = Image.new("RGB", (320, 224), "#87bee4")
    draw = ImageDraw.Draw(image)
    draw.ellipse((230, 15, 275, 60), "#ffe898")
    draw.polygon([(0, 130), (82, 44), (155, 110), (218, 71), (320, 130)], "#576781")
    draw.rectangle((0, 125, 320, 224), "#698c70")
    draw.ellipse((77, 168, 237, 193), "#354840")
    draw.rounded_rectangle((94, 72, 196, 179), radius=16, fill="#ec6438")
    draw.ellipse((94, 63, 196, 88), "#ffba81")
    draw.ellipse((112, 67, 178, 80), "#763b29")
    return image


def check_image(image, size, mode):
    if image.size != size or image.mode != mode:
        raise ValueError(f"Expected {mode} {size}, got {image.mode} {image.size}.")
    lo, hi = image.convert("L").getextrema()
    if hi - lo < 8:
        raise ValueError(f"Low-contrast {mode} output ({lo}..{hi}).")
    print(f"{mode} {size[0]}x{size[1]} | luminance {lo}..{hi}")


def checkpoint():
    pass


@torch.inference_mode()
def ernie_mini():
    from diffusion.ernie_image import runtime
    from diffusion.ernie_image.network import Dimensions, Flow

    runtime.require_cuda()
    torch.manual_seed(23)
    spec = Dimensions(width=128, heads=2, inner=256, layers=2, text=32, channels=4, axes=(16, 24, 24))
    model = Flow(spec).eval().to("cuda", torch.bfloat16)
    positive = torch.randn(1, 5, spec.text)
    negative = torch.zeros_like(positive)
    base = runtime.sample(model, [positive, negative], 128, 64, 42, 3, 4., checkpoint, None)
    turbo = runtime.sample(model, [positive], 128, 64, 42, 3, 1., checkpoint, None)
    if base.shape != (1, 4, 4, 8) or turbo.shape != base.shape or torch.equal(base, turbo):
        raise ValueError("Unexpected ERNIE latent shape or identical guided and unguided predictions.")
    print("ERNIE miniature BF16 flow | synthetic weights | CFG 4 and 1")


def render(case, path, models):
    image = sample()
    if case in ("depth-v2", "depth-v3"):
        from nodes.depth_anything.images import estimate
        v2 = case == "depth-v2"
        name = "Depth Anything V2" if v2 else "Depth Anything 3"
        output, mask, cutout, w, h = estimate(
            name, image, str(path), 252, "cuda", "long", "original", "inverse" if v2 else "percentile",
            0, 100, 1, 0, False, "range", 50, 100, 5, False, check=checkpoint)
        check_image(output, image.size, "RGB")
        check_image(mask, image.size, "L")
        if (w, h) != image.size or mask.tobytes() != cutout.getchannel("A").tobytes():
            raise ValueError("Depth dimensions or cutout alpha mismatch.")
        return [output, mask, cutout]
    if case == "depth-video":
        from nodes.depth_anything.video import estimate
        frames = Series(35, lambda i: ImageChops.offset(image, i * 3, 0))
        values, masks, fps, count = estimate(frames, "", "", 24, str(path), 252, "cuda",
                                             False, 50, 100, 5, False, check=checkpoint)
        if (fps, count, values.length, masks.length) != (24, 35, 35, 35):
            raise ValueError("Video duration or frame count mismatch.")
        outputs = list(values)
        for frame in outputs:
            check_image(frame, image.size, "RGB")
        for index in (0, 23, 24, 31, 32, 34):
            if masks.item(index).size != image.size:
                raise ValueError("Mask dimensions changed across a temporal window.")
        if outputs[0].tobytes() == outputs[-1].tobytes():
            raise ValueError("Moving input produced identical depth frames.")
        return outputs
    if case == "birefnet":
        from nodes.birefnet import runtime
        print("BiRefNet variant:", runtime.architecture_for(path))
        try:
            result = runtime.remove_background(image, {"path": str(path), "resolution": "auto", "device": "cuda"})
            check_image(result["mask"], image.size, "L")
            if result["mask"].tobytes() != result["out"].getchannel("A").tobytes():
                raise ValueError("BiRefNet alpha mismatch.")
            return [result["out"], result["mask"]]
        finally:
            runtime.release_model()
    if case == "kandinsky":
        from diffusion.values import QwenCheckpoint
        model = QwenCheckpoint.from_path("diffusion_model", str(path), 0, 0)
        vae = QwenCheckpoint.from_path("vae", str(models / "vae" / sr.VAE), 0, 0)
        output = sr.render(image, model, vae, "2", 4, checkpoint=checkpoint)
        check_image(output, (image.width * 2, image.height * 2), "RGBA")
        return [output]
    raise ValueError(case)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--models", type=Path, default=ROOT / "models", help="Models root including vae/")
    parser.add_argument("--weights", type=Path, help="Override the local weights for the selected case")
    parser.add_argument("--output", type=Path, help="Optional new directory for the sample and result PNGs")
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    if not torch.cuda.is_available():
        parser.error("CUDA is unavailable.")
    models = args.models.resolve()
    if args.case == "ernie-mini":
        if args.weights or args.output:
            parser.error("ernie-mini uses synthetic weights and produces no images.")
        path = None
    else:
        path = (args.weights or models / CASES[args.case]).resolve(strict=True)
    print(torch.cuda.get_device_name(), args.case, path.name if path else "", flush=True)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    if path is None:
        ernie_mini()
        outputs = []
    else:
        outputs = render(args.case, path, models)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() / 2**20
    if not peak:
        raise RuntimeError("No CUDA allocation recorded.")
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        sample().save(args.output / "input.png")
        for index, result in enumerate(outputs):
            result.save(args.output / f"result-{index}.png")
    print(f"PASS {args.case} | {time.perf_counter()-start:.2f} s | peak PyTorch {peak:.0f} MiB")


if __name__ == "__main__":
    main()
