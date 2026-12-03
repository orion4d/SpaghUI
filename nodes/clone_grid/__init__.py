from clone_images import APPEARANCE, CANVAS, GRID, GRID_MODES, OUTPUTS, grid
from utility_fields import choice, slot, utility


def clone(image, mask, *settings, checkpoint):
    return grid((image,), mask, *settings, checkpoint=checkpoint)


NODE = utility("Clone Grid (X/Y)", "Clones", clone, (
    slot("image", "Image", "image"), slot("mask", "Mask", "image", optional=True),
    choice("canvas_mode", "Canvas mode", "custom", (*GRID_MODES, ("match_input", "Match input"))),
    *CANVAS, *GRID, *APPEARANCE,
), OUTPUTS, category="Composition", icon="▦", uses_checkpoint=True,
    description="Repeats one image in a grid with spacing, staggered rows and columns, and a clone mask.")
