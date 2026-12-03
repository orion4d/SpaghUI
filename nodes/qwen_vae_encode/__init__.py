from diffusion import qwen_runtime
from utility_fields import slot, utility


def encode(image, models, *, checkpoint):
    return qwen_runtime().encode_image(models, image, checkpoint)


NODE = utility("Qwen VAE Encode", "Latents", encode, (
    slot("image", "Image", "image"),
    slot("models", "VAE", "vae", accepts=("vae", "diffusion_models")),
), (("out", "Latent", "latent"),), category="Diffusion", icon="▧", volatile=True, uses_checkpoint=True,
    description="Encodes an image for Qwen Image 2.1, Krea 2, Z-Image or MOSS-Image img2img. Select the matching VAE; AE uses RGB and 16-channel latents.")
