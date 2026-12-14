"""Autonomous Ultimate SD Upscale-inspired node for SpaghUI."""
from pathlib import Path
import json
import subprocess
import sys

from app_paths import PROJECT_ROOT
from node_extensions import Routes, web
from diffusion.sampling import SAMPLERS, SCHEDULERS
from utility_fields import choice, flag, number, slot, text, utility
from .process import upscale


NODE = utility("Ultimate SD Upscale", "Tiled diffusion", upscale, (
    slot("image", "Image", "image"),
    slot("model", "Model", "diffusion_model", accepts=("diffusion_model", "diffusion_models")),
    slot("positive", "Positive", "conditioning", lazy=True),
    slot("negative", "Negative", "conditioning", optional=True, lazy=True),
    slot("vae", "VAE", "vae", accepts=("vae", "diffusion_models")),
    number("upscale_by", "Upscale by", 2, minimum=.05, maximum=8, step=.05),
    number("seed", "Seed", 415620, minimum=0, maximum=2**53 - 1, step=1),
    number("steps", "Steps", 8, minimum=1, maximum=150, step=1),
    number("cfg", "CFG", 1, minimum=0, maximum=30, step=.05),
    choice("sampler_name", "Sampler", "euler", tuple((name, name) for name in SAMPLERS)),
    choice("scheduler", "Scheduler", "simple", tuple((name, name) for name in SCHEDULERS)),
    number("denoise", "Denoise", .2, minimum=0, maximum=1, step=.01),
    text("upscale_model", "Upscale model path", "", maximum=4096),
    choice("mode_type", "Tile order", "linear", (("linear", "Linear"), ("chess", "Chess"), ("none", "None"))),
    number("tile_width", "Tile width", 512, minimum=64, maximum=2048, step=1),
    number("tile_height", "Tile height", 512, minimum=64, maximum=2048, step=1),
    number("mask_blur", "Mask blur", 8, minimum=0, maximum=64, step=1),
    number("tile_padding", "Tile padding", 32, minimum=0, maximum=512, step=1),
    choice("seam_fix_mode", "Seam fix", "none", (("none", "None"), ("band", "Band Pass"),
        ("half", "Half Tile"), ("half_intersections", "Half Tile + Intersections"))),
    number("seam_fix_denoise", "Seam denoise", .15, minimum=0, maximum=1, step=.01),
    number("seam_fix_width", "Seam width", 64, minimum=1, maximum=512, step=1),
    number("seam_fix_mask_blur", "Seam mask blur", 8, minimum=0, maximum=64, step=1),
    number("seam_fix_padding", "Seam padding", 32, minimum=0, maximum=512, step=1),
    flag("force_uniform_tiles", "Uniform tiles", True),
    flag("tiled_decode", "Tiled VAE decode", True),
), (("out", "Image", "image"),), category="Upscale", icon="↟", volatile=True, uses_checkpoint=True,
    description="Upscale then refine with tiled img2img. Connect Model, Conditioning and VAE. "
                "Optional Spandrel model path; empty uses Lanczos. Set Upscale by to 1 for an already upscaled image.")

ROUTES = Routes()


@ROUTES.post("/api/ultimate-sd-upscale/models")
async def listing(request):
    from .upscaler import files
    return web.json_response({"files": files()})


@ROUTES.post("/api/ultimate-sd-upscale/pick")
async def pick(request):
    data = await request.json()
    from model_paths import preferred_directory, resolve_project_model
    current = resolve_project_model(data["path"]) if data.get("path") else preferred_directory("upscale_models")
    directory = current.parent if current.suffix else current
    result = subprocess.run([sys.executable, str(Path(__file__).with_name("pick_model.py")), str(directory)],
        capture_output=True, text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if result.returncode:
        raise ValueError("The upscale-model picker could not be opened.")
    return web.json_response({"path": json.loads(result.stdout)})
