"""Standalone BiRefNet background removal, with package-owned routes and editor."""
from nodes import Node
from node_extensions import Routes, web

ROUTES = Routes()


def process(params, image, *, checkpoint):
    from .runtime import remove_background
    return remove_background(image, params, checkpoint)


@ROUTES.get("/api/birefnet/models")
async def models(request):
    from .files import model_list, MODEL_ROOT
    return web.json_response({"directory": str(MODEL_ROOT), "models": model_list()})


@ROUTES.post("/api/birefnet/pick")
async def pick(request):
    from .files import pick_model
    return web.json_response(pick_model((await request.json()).get("path", "")))


@ROUTES.post("/api/birefnet/release")
async def release(request):
    from .runtime import release_model
    release_model()
    return web.json_response({"released": True})


NODE = Node(
    "BiRefNet Remove Background", "✂", "Image",
    process, ports=(("image", "Image"),),
    outputs=(("out", "Image"), ("mask", "Mask")),
    preserve_mode=True, uses_checkpoint=True, volatile=True,
    group="Background removal",
    fields={
        "path": {"kind": "text", "label": "Model", "default": "", "hidden": True, "maximumLength": 4096},
        "resolution": {"kind": "select", "label": "Resolution", "default": "auto",
                       "options": [(value, label) for value, label in
                                   (("auto", "Auto (model default)"), ("512", "512"),
                                    ("1024", "1024"), ("1536", "1536"), ("2048", "2048"), ("2560", "2560"))]},
        "device": {"kind": "select", "label": "Device", "default": "auto",
                   "options": [("auto", "Auto"), ("cuda", "CUDA"), ("cpu", "CPU")]},
        "precision": {"kind": "select", "label": "Precision", "default": "auto",
                      "options": [("auto", "Auto"), ("fp16", "FP16"), ("fp32", "FP32")]},
        "keep_on_gpu": {"kind": "boolean", "label": "Keep on GPU", "default": False},
        "invert_mask": {"kind": "boolean", "label": "Invert mask", "default": False},
    },
    description="Load local 1038lab BiRefNet weights and extract the foreground. "
                "Outputs a transparent RGBA image and a grayscale foreground mask at the original size.",
)
