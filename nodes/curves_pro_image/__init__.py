import json
from dataclasses import replace
from node_extensions import Routes, web
from color_models import display_image

from PIL import Image, ImageOps

from metanode_color import DEFAULT_CURVES, apply_effects, normalized_curves
from utility_fields import slot, text, utility


def _preview_image(image):
    image = display_image(image)
    if max(image.size) > 1024:
        return ImageOps.contain(image, (1024, 1024), Image.Resampling.LANCZOS)
    return image.copy()


def process(image, curves, mask, node_context=None):
    params = {"all_curves_json": curves}
    result = apply_effects(image, [{"enabled": True, "type": "curves", "params": params}])
    if node_context:
        preview = _preview_image(image)
        node_context.inputs["image"] = node_context.image(preview, "input_image")
        node_context.save({"curves_json": curves, "original_size": list(image.size)})
    log = json.dumps({"dimensions": list(image.size), "courbes": normalized_curves(curves)}, ensure_ascii=False)
    return result, mask if mask is not None else Image.new("L", image.size, 0), log


NODE = utility("Appliquer les courbes Pro", None, process, (
    slot("image", "Image", "image"), text("curves_json", "Courbes JSON", json.dumps(DEFAULT_CURVES),
                                       multiline=True, accepts_number=False),
    slot("mask", "Masque", "image", optional=True),
), (("out", "Image", "image"), ("out_mask", "Masque", "image"), ("out_log", "Journal", "text")),
    category="ColorGrading", description="Applique des courbes RVB et transmet le masque.")


# Capture the input once during normal execution; live edits use its browser
# preview and never schedule another upstream evaluation.
NODE = replace(NODE, uses_node_context=True)
ROUTES = Routes()


@ROUTES.get("/api/curves-pro/source/{asset}")
async def source_preview(request):
    import imaging
    from nodes.source import DEMO, load_asset

    asset = request.match_info["asset"]
    image = _preview_image(DEMO if asset == "demo" else load_asset(asset))
    return web.Response(body=imaging.png(image), content_type="image/png")
