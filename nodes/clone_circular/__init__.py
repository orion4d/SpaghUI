from clone_images import APPEARANCE, CANVAS, CIRCLE, OUTPUTS, circle
from utility_fields import slot, utility


def clone(image, mask, *settings, checkpoint):
    return circle((image,), mask, *settings, checkpoint=checkpoint)


NODE = utility("Clone Circular", "Clones", clone, (
    slot("image", "Image", "image"), slot("mask", "Mask", "image", optional=True),
    *CANVAS, *CIRCLE, *APPEARANCE,
), OUTPUTS, category="Composition", icon="◌", uses_checkpoint=True,
    description="Repeats one image along a circle or arc with fixed or inward-facing clones.")
