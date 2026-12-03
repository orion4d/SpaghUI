from diffusion.seedvr2 import decode
from utility_fields import number, slot, utility


def process(vae, latent, tile, overlap, *, checkpoint):
    return decode(vae, latent, tile, overlap, checkpoint)


NODE = utility("SeedVR2 VAE Decode (Tiled)", "SeedVR2", process, (
    slot("vae", "VAE", "vae"),
    slot("latent", "Latent", "latent"),
    number("tile", "Tile size", 512, minimum=64, maximum=1024, step=16),
    number("overlap", "Overlap", 128, minimum=0, maximum=496, step=16),
), (("out", "Image", "image"),), category="Diffusion", icon="▧",
    volatile=True, uses_checkpoint=True,
    description="Decodes a SeedVR2 image latent in overlapping tiles. Tile size and overlap are in output pixels.")
