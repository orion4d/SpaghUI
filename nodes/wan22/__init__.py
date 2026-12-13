"""Wan 2.2 TI2V 5B graph nodes for SpaghUI."""

from diffusion import qwen_runtime
from diffusion.extensions import register
from diffusion.wan22 import WanBackend, make_latent, require
from utility_fields import number, slot, text, utility

register("wan22", WanBackend())


def prompt(encoder, prompt, *, checkpoint):
    return qwen_runtime().encode(require(encoder, "text_encoder"), prompt, checkpoint)


def decode(vae, latent, *, checkpoint):
    runtime = qwen_runtime()
    from diffusion.wan22.run import decode as decode_video

    return decode_video(runtime, vae, latent, checkpoint)


NODES = {
    "wan22_text_encode": utility(
        "Wan 2.2 Text Encode",
        "Conditioning",
        prompt,
        (
            slot("encoder", "Text Encoder", "text_encoder"),
            text("prompt", "Prompt", multiline=True, maximum=20000),
        ),
        (("out", "Conditioning", "conditioning"),),
        category="Diffusion",
        icon="T",
        editor="text",
        volatile=True,
        uses_checkpoint=True,
        description="UMT5 XXL for Wan 2.2 TI2V 5B. Local tokenizer, maximum 512 tokens.",
    ),
    "wan22_video_latent": utility(
        "Wan 2.2 Video Latent",
        "Latents",
        make_latent,
        (
            slot("first", "First image", "image", optional=True),
            slot("vae", "VAE", "vae", optional=True),
            number("width", "Width", 1280, minimum=64, maximum=2048, step=32),
            number("height", "Height", 704, minimum=64, maximum=2048, step=32),
            number("frames", "Frames", 33, minimum=5, maximum=1025, step=4),
            number("shift", "Shift", 8, minimum=0.1, maximum=30, step=0.1),
        ),
        (("out", "Video latent", "latent"),),
        category="Diffusion",
        icon="▧",
        volatile=True,
        uses_checkpoint=True,
        description="TI2V 5B. For I2V connect one image and Wan 2.2 VAE. Center crop to fit. Use multiples of 32 and 4n+1 frames.",
    ),
    "wan22_vae_decode": utility(
        "Wan 2.2 VAE Decode",
        "Latents",
        decode,
        (
            slot("vae", "VAE", "vae"),
            slot("latent", "Latent", "latent"),
        ),
        (("out", "Frames", "image"),),
        category="Diffusion",
        icon="▧",
        volatile=True,
        uses_checkpoint=True,
        description="Decode 48-channel Wan 2.2 TI2V 5B latents to RGB frames for Build Video.",
    ),
}
