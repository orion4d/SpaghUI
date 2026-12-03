from clone_images import APPEARANCE, CANVAS, CIRCLE, OUTPUTS, SHUFFLE, circle, folder_sprites
from image_folders import DIRECTORY_FIELDS
from utility_fields import utility


def clone(directory, path, shuffle, seed, *settings, checkpoint):
    return circle(folder_sprites(directory, path, shuffle, seed), None, *settings, checkpoint=checkpoint)


NODE = utility("Clone Circular (Path)", "Clones", clone, (
    *DIRECTORY_FIELDS, *SHUFFLE, *CANVAS, *CIRCLE, *APPEARANCE,
), OUTPUTS, category="Composition", editor="directory", icon="◌", uses_checkpoint=True, volatile=True,
    description="Places images from a folder along a circle or arc, with optional seeded shuffling.")
