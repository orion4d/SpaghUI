from diffusion.seedvr2_image import prepare
from utility_fields import slot, utility


NODE = utility("Pre-Process SeedVR2 Input", "SeedVR2", prepare,
    (slot("image", "Resized image", "image"),), (("out", "Image", "image"),),
    category="Diffusion", icon="▧",
    description="Pads an RGB image on the right and bottom to multiples of 16. Keep the original resized image for post-processing.")
