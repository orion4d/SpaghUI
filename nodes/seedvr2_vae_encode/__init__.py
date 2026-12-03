from diffusion.seedvr2 import encode
from utility_fields import number, slot, utility


def process(vae, image, tile, overlap, *, checkpoint):
    return encode(vae, image, tile, overlap, checkpoint)


NODE = utility("SeedVR2 VAE Encode (Tiled)", "SeedVR2", process, (
    slot("vae", "VAE", "vae"),
    slot("image", "Image", "image"),
    number("tile", "Tile size", 512, minimum=64, maximum=1024, step=16),
    number("overlap", "Overlap", 128, minimum=0, maximum=496, step=16),
), (("out", "Latent", "latent"),), category="Diffusion", icon="▧",
    volatile=True, uses_checkpoint=True,
    description="Encodes a padded single image in overlapping tiles and keeps the stitched latent in RAM.")
