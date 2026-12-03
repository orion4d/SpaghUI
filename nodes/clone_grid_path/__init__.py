from clone_images import APPEARANCE, CANVAS, GRID, GRID_MODES, OUTPUTS, SHUFFLE, folder_sprites, grid
from image_folders import DIRECTORY_FIELDS
from utility_fields import choice, utility


def clone(directory, path, shuffle, seed, *settings, checkpoint):
    return grid(folder_sprites(directory, path, shuffle, seed), None, *settings, checkpoint=checkpoint)


NODE = utility("Clone Grid (Path)", "Clones", clone, (
    *DIRECTORY_FIELDS, *SHUFFLE, choice("canvas_mode", "Canvas mode", "custom", GRID_MODES),
    *CANVAS, *GRID, *APPEARANCE,
), OUTPUTS, category="Composition", editor="directory", icon="▦", uses_checkpoint=True, volatile=True,
    description="Fills a grid with images from a folder. Use a seed to shuffle their order reproducibly.")
