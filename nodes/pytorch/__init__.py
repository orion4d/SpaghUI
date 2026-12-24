"""Native Spandrel model sockets and the original single-node workflow."""
from dataclasses import replace

from graph_values import UpscaleModel
from nodes import ModelFiles, Node
from utility_fields import choice, flag, number, slot, utility
from .inference import read_model, upscale
from .tiled import render
from .pixel_shift import PixelShift, offsets


def load(params, *, model):
    read_model(*model)
    return {"out": UpscaleModel(*model)}


def run(model, image, *options, checkpoint, node_context=None):
    if not isinstance(model, UpscaleModel):
        raise ValueError("Connect a Load Upscale Model node.")
    return render(image, model, *options, checkpoint=checkpoint, context=node_context)


def process(params, image, *, model):
    return upscale(image, *model)


NODE = Node("Upscale PyTorch (Legacy)", "↟", "Upscale", process, models=ModelFiles(
    "PyTorch", "Modèle", (".pth", ".pt", ".safetensors"), "pytorch_directory", read_model.cache_clear,
))
INPUTS = (slot("upscale_model", "Upscale model", "upscale_model"), slot("image", "Image", "image"))
IMAGE = (("out", "Image", "image"),)
TILE_FIELDS = (
    number("tile_size", "Tile size", 512, minimum=64, maximum=4096, step=1),
    number("overlap", "Overlap", 32, minimum=0, maximum=1024, step=1),
    number("feather", "Feather", 0, minimum=0, maximum=4096, step=1),
)
MEMORY_FIELDS = (
    flag("clear_memory", "Release model", False, socket=False),
    choice("precision", "Precision", "auto", (
        ("auto", "Auto"), ("fp32", "Float32"), ("fp16", "Float16"), ("bf16", "BFloat16"))),
)


def pixel_shift(model, image, passes, seed, flip, translate, amount, interpolation,
                fusion, weight, sharpen, strength, tile, overlap, feather, release, precision,
                *, checkpoint, node_context=None):
    if not isinstance(model, UpscaleModel):
        raise ValueError("Connect a Load Upscale Model node.")
    plan = tuple(offsets(passes, seed, amount if translate else 0, flip, interpolation))
    shift = PixelShift(plan, interpolation, fusion, weight, strength if sharpen else 0)
    return render(image, model, tile=tile, overlap=overlap, feather=feather, release=release,
                  precision=precision, checkpoint=checkpoint, context=node_context, shift=shift)


PIXEL_SHIFT = utility("Pixel Shift Upscale", "PyTorch", pixel_shift, INPUTS + (
    number("passes", "Passes", 4, minimum=1, maximum=32, step=1),
    number("seed", "Seed", 42, minimum=0, maximum=2**53 - 1, step=1),
    flag("use_flip", "Flip", True, socket=False),
    flag("use_translate", "Translate", True, socket=False),
    number("translate_pixels", "Shift (px)", 0.5, minimum=0, maximum=8, step=0.05),
    choice("interpolation", "Shift interpolation", "bicubic", (
        ("bicubic", "Bicubic"), ("bilinear", "Bilinear"), ("nearest", "Nearest"))),
    choice("fusion_mode", "Fusion", "mix", (("mean", "Mean"), ("median", "Median"), ("mix", "Mix"))),
    number("mix_weight", "Median weight", 0.5, minimum=0, maximum=1, step=0.05),
    flag("use_unsharp", "Sharpen", True, socket=False),
    number("unsharp_amount", "Sharpness", 0.3, minimum=0, maximum=2, step=0.05),
) + TILE_FIELDS + MEMORY_FIELDS, IMAGE, category="Upscale", icon="↟", uses_checkpoint=True,
    description="Fuse aligned passes at the model's native scale. The first pass is unmodified. "
                "Mix blends the mean (0) and median (1). Connect Seed to vary the shifts between runs.")

TILED = utility("Tiled Image Upscale (With Model)", "PyTorch", run, INPUTS + (
    number("upscale_factor", "Upscale factor", 4.0, minimum=1, maximum=16, step=0.1),
) + TILE_FIELDS + (
    choice("resample_method", "Resample method", "lanczos", (
        ("nearest-exact", "Nearest exact"), ("bilinear", "Bilinear"), ("area", "Area"),
        ("bicubic", "Bicubic"), ("lanczos", "Lanczos"))),
) + MEMORY_FIELDS, IMAGE, category="Upscale", icon="↟", uses_checkpoint=True,
    description="Set the final scale independently of the model. Overlap is in input pixels. "
                "Feather is in output pixels (0 = automatic). Release model frees the upscale cache after use.")

NODES = {
    "pytorch": NODE,
    "load_upscale_model": Node(
        "Load Upscale Model", "↟", "Upscale", load, ports=(), group="PyTorch",
        models=ModelFiles("Upscale", "Model", (".pth", ".pt", ".safetensors"),
                          "upscale_model_directory", read_model.cache_clear),
        outputs=(("out", "Upscale model"),), output_types={"out": "upscale_model"},
        description="Select a local Spandrel RGB model. The directory is shared by all Load Upscale Model nodes."),
    "upscale_image": utility("Upscale Image (using Model)", "PyTorch", run, INPUTS, IMAGE,
                             category="Upscale", icon="↟", uses_checkpoint=True,
                             description="Use the model's native scale, including 1× restoration."),
    "tiled_image_upscale": replace(TILED, uses_node_context=True),
    "pixel_shift_upscale": replace(PIXEL_SHIFT, uses_node_context=True),
}
WEB_MODULES = {"tiled_image_upscale": "summary.js", "pixel_shift_upscale": "summary.js"}
