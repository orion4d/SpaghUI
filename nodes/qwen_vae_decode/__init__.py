from diffusion import qwen_runtime
from utility_fields import slot, utility


def decode(models, latent, *, checkpoint):
    return qwen_runtime().decode(models, latent, checkpoint)


NODE = utility("Qwen VAE Decode", "Latents", decode, (
    slot("models", "VAE", "vae", accepts=("vae", "diffusion_models")), slot("latent", "Latent", "latent"),
), (("out", "Image", "image"),), category="Diffusion", icon="▧", volatile=True, uses_checkpoint=True,
    description="Decodes Qwen, Krea 2, Z-Image or MOSS-Image latents with the matching VAE. AE outputs RGB; Qwen 2.1 outputs RGBA.")
