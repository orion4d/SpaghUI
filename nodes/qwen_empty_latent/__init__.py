from diffusion.values import QwenLatent
from utility_fields import number, utility


def latent(width, height):
    if width % 32 or height % 32:
        raise ValueError("Qwen latent dimensions must be multiples of 32.")
    return QwenLatent(width, height)


NODE = utility("Qwen Empty Latent", "Latents", latent, (
    number("width", "Width", 1024, minimum=256, maximum=2048, step=1),
    number("height", "Height", 1024, minimum=256, maximum=2048, step=1),
), (("out", "Latent", "latent"),), category="Diffusion", icon="▧",
    description="Sets the output image dimensions in multiples of 32.")
