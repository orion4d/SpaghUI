"""Autonomous layer, crop, gradient and shadow tools."""
from node_extensions import adapt_node
from .api import ROUTES
from .drop_shadow_node import Orion4D_DropShadow
from .gradient_fill_node import Orion4D_GradientFillV2
from .interactive_crop_node import InteractiveCropNode, PasteCroppedImageNode
from .layer_manager_node import LayerManagerNode

NODES = {
    "Orion4D_DropShadow": adapt_node(Orion4D_DropShadow, "Drop Shadow", "Orion4D Layers", field_ports=()),
    "Orion4D_GradientFillV2": adapt_node(Orion4D_GradientFillV2, "Fill / Gradient Generator", "Orion4D Layers", field_ports=()),
    "InteractiveCropNode": adapt_node(InteractiveCropNode, "Interactive Crop", "Orion4D Layers", field_ports=()),
    "PasteCroppedImageNode": adapt_node(PasteCroppedImageNode, "Paste Cropped Image", "Orion4D Layers"),
    "Orion4D_LayerManager": adapt_node(LayerManagerNode, "Layer Manager", "Orion4D Layers", dynamic_layers=20, field_ports=()),
}

WEB_MODULES = {"PasteCroppedImageNode": "no-editor.js"}


def shadow_editor_inputs(images):
    image, mask = images.get("image"), images.get("mask")
    if image is not None and mask is not None:
        if image.size != mask.size:
            raise ValueError("The mask must have the same dimensions as the image.")
        image = image.convert("RGBA")
        image.putalpha(mask.convert("L"))
        images["image"] = image
    return images

EDITOR_INPUTS = {"Orion4D_DropShadow": shadow_editor_inputs}
