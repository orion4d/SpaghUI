from diffusion import qwen_runtime
from utility_fields import slot, text, utility


def encode(models, prompt, *, checkpoint):
    return qwen_runtime().encode(models, prompt, checkpoint)


NODE = utility("Qwen Text Encode", "Conditioning", encode, (
    slot("models", "Text Encoder", "text_encoder", accepts=("text_encoder", "diffusion_models")),
    text("prompt", "Prompt", multiline=True, maximum=20_000),
), (("out", "Conditioning", "conditioning"),), category="Diffusion", editor="text", icon="T",
    volatile=True, uses_checkpoint=True, description="Encodes a prompt for Qwen Image 2.1, Krea 2, Z-Image or MOSS-Image according to the selected text encoder. Supports mixed FP8/NVFP4 Qwen3 weights.")
