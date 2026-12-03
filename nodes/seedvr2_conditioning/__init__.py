from diffusion.seedvr2 import condition
from utility_fields import slot, utility


NODE = utility("Apply SeedVR2 Conditioning", "SeedVR2", condition, (
    slot("model", "Model", "diffusion_model"),
    slot("latent", "Latent", "latent"),
), (("positive", "Positive", "conditioning"), ("negative", "Negative", "conditioning")),
    category="Diffusion", icon="T", volatile=True,
    description="Pairs the encoded image with the positive and negative conditioning embedded in the SeedVR2 checkpoint.")
