"""SDXL Base graph nodes. Discovery and catalogue inspection do not import torch."""

from diffusion import qwen_runtime
from diffusion.extensions import register
from diffusion.values import QwenLatent, component
from .session import prepare
from utility_fields import number, slot, text as text_input, utility


MIN_SIDE, MAX_SIDE = 64, 2048


def require(value, kind):
    spec = component(value, kind)
    if spec.family != "sdxl":
        raise ValueError(f"{spec.path.name} does not contain a compatible SDXL Base {kind.replace('_', ' ')}.")
    return spec


def dimensions(width, height):
    if any(n % 8 or not MIN_SIDE <= n <= MAX_SIDE for n in (width, height)):
        raise ValueError(f"SDXL width and height must be multiples of 8 between {MIN_SIDE} and {MAX_SIDE}.")
    return int(width), int(height)


def empty(width, height):
    return QwenLatent(*dimensions(width, height), family="sdxl")


def prompt(clip, prompt, *, checkpoint):
    runtime = qwen_runtime()
    active, check = prepare(runtime, require(clip, "text_encoder"), checkpoint)
    return runtime.encode(active, prompt, check)


def decode(vae, latent, *, checkpoint):
    return qwen_runtime().decode(require(vae, "vae"), latent, checkpoint)


def encode(image, vae, *, checkpoint):
    return qwen_runtime().encode_image(require(vae, "vae"), image, checkpoint)


class SDXLBackend:
    label = "SDXL"
    checkpoint_components = {("sdxl", "sdxl")}
    control_modes = {"openpose": 0, "depth": 1, "softedge": 2, "canny": 3, "lineart": 3,
                     "normal": 4, "segmentation": 5}

    @staticmethod
    def matches(file, keys, kind):
        def has(key, shape):
            return key in keys and tuple(file.get_slice(key).get_shape()) == shape

        if kind == "controlnet":
            from .union import detect
            return detect(file, keys)
        if kind == "diffusion_model":
            prefix = "model.diffusion_model."
            return (not {"v_pred", "ztsnr"}.intersection(keys)
                    and has(prefix + "input_blocks.0.0.weight", (320, 4, 3, 3))
                    and has(prefix + "label_emb.0.0.weight", (1280, 2816))
                    and prefix + "output_blocks.0.1.transformer_blocks.9.attn2.to_k.weight" in keys)
        if kind == "text_encoder":
            return (has("conditioner.embedders.0.transformer.text_model.embeddings.token_embedding.weight",
                        (49408, 768))
                    and has("conditioner.embedders.1.model.token_embedding.weight", (49408, 1280))
                    and "conditioner.embedders.1.model.text_projection" in keys)
        if kind == "vae":
            # A different full checkpoint can include the same VAE layout.
            if "model.diffusion_model.input_blocks.0.0.weight" in keys and not SDXLBackend.matches(
                    file, keys, "diffusion_model"):
                return False
            return any(has(prefix + "encoder.conv_in.weight", (128, 3, 3, 3))
                       and has(prefix + "decoder.conv_in.weight", (512, 4, 3, 3))
                       and has(prefix + "post_quant_conv.weight", (4, 4, 1, 1))
                       for prefix in ("first_stage_model.", "vae.", ""))
        return False

    @staticmethod
    def begin():
        from nodes.image_models import runtime
        if runtime._cached is not None:
            runtime.release()

    @staticmethod
    def encode(*args, **kwargs):
        from .run import encode_text
        return encode_text(*args, **kwargs)

    @staticmethod
    def sample(*args, **kwargs):
        from .run import sample
        return sample(*args, **kwargs)

    @staticmethod
    def decode(*args, **kwargs):
        from .run import decode
        return decode(*args, **kwargs)

    @staticmethod
    def encode_image(*args, **kwargs):
        from .run import encode_image
        return encode_image(*args, **kwargs)


register("sdxl", SDXLBackend())

NODES = {
    "sdxl_text_encode": utility(
        "SDXL Text Encode", "Conditioning", prompt,
        (slot("clip", "CLIP", "text_encoder"), text_input("prompt", "Prompt", multiline=True, maximum=20000)),
        (("out", "Conditioning", "conditioning"),), editor="text", category="Diffusion", icon="T",
        volatile=True, uses_checkpoint=True, description="Encode a positive or negative prompt with CLIP-L and OpenCLIP bigG."),
    "sdxl_empty_latent": utility(
        "SDXL Empty Latent", "Latents", empty,
        (number("width", "Width", 1024, minimum=MIN_SIDE, maximum=MAX_SIDE, step=8),
         number("height", "Height", 1024, minimum=MIN_SIDE, maximum=MAX_SIDE, step=8)),
        (("out", "Latent", "latent"),), category="Diffusion", icon="▧",
        description="Set the image size in multiples of 8. Try 1024 × 1024 for SDXL Base."),
    "sdxl_vae_decode": utility(
        "SDXL VAE Decode", "Latents", decode,
        (slot("vae", "VAE", "vae"), slot("latent", "Latent", "latent")),
        (("out", "Image", "image"),), category="Diffusion", icon="▧", volatile=True, uses_checkpoint=True,
        description="Decode a four-channel SDXL latent to an RGB image."),
    "sdxl_vae_encode": utility(
        "SDXL VAE Encode", "Latents", encode,
        (slot("image", "Image", "image"), slot("vae", "VAE", "vae")),
        (("out", "Latent", "latent"),), category="Diffusion", icon="▧", volatile=True, uses_checkpoint=True,
        description="Encode an RGB image for SDXL img2img. Set KSampler Denoise below 1."),
}
