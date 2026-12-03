from diffusion.seedvr2_image import restore
from utility_fields import choice, slot, utility


NODE = utility("Post-Process SeedVR2 Output", "SeedVR2", restore, (
    slot("image", "Decoded image", "image"),
    slot("reference", "Original resized image", "image"),
    choice("correction", "Color correction", "lab", (
        ("lab", "Lab"), ("wavelet", "Wavelet"), ("adain", "AdaIN"), ("none", "None"))),
), (("out", "Image", "image"),), category="Diffusion", icon="▧",
    description="Crops away padding, restores the reference alpha channel and optionally matches its colors.")
