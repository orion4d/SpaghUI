"""Native Kandinsky ImageSR 2.0 4B BF16 node. No imports from ComfyUI."""
from diffusion.values import component

from imaging import MAX_IMAGE_PIXELS
from utility_fields import choice, number, slot, utility

MODEL = "kandinsky_imagesr_2_0_bf16.safetensors"
VAE = "kandinsky_imagesr_2_0_vae.safetensors"

# Calibrated one-step noise levels from Kandinsky Lab's ImageSR pipeline.
TIMES = {
    1: (0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.10, 0.118),
    2: (0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30),
    4: (0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38),
}


def render(image, model, vae, scale, creativity, *, checkpoint):
    import torch

    checkpoint()
    factor = int(scale)
    size = (image.width * factor, image.height * factor)
    if size[0] * size[1] > MAX_IMAGE_PIXELS:
        raise ValueError(f"{size[0]} × {size[1]} exceeds {MAX_IMAGE_PIXELS / 1e6:g} MP. "
                         "Choose a lower scale or resize the source.")
    model = component(model, "diffusion_model")
    vae = component(vae, "vae")
    if model.loras or vae.loras:
        raise ValueError("Kandinsky ImageSR requires the original BF16 model and VAE without LoRAs.")
    paths = model.path, vae.path
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError("Kandinsky ImageSR 2.0 BF16 requires a CUDA GPU with native BF16 support.")

    from .model import predictor
    from .tiles import assemble

    # Release cached diffusion components only when the next stage needs the space.
    torch.cuda.empty_cache()
    if torch.cuda.mem_get_info()[0] < 11 * 2**30:
        from diffusion import qwen_runtime
        qwen_runtime().release("transformer", "text_encoder", "vae", "vae_encoder")
        torch.cuda.empty_cache()
    predict = None
    try:
        with torch.inference_mode():
            predict = predictor(*paths, TIMES[factor][creativity], checkpoint)
            return assemble(image, factor, predict, checkpoint)
    except torch.cuda.OutOfMemoryError:
        raise ValueError("Insufficient VRAM for Kandinsky ImageSR 4B BF16. "
                         "Release other GPU models and retry. Output tiles are fixed at 1024 px.") from None
    finally:
        del predict
        torch.cuda.empty_cache()


NODES = {
    "kandinsky_imagesr": utility(
        "Kandinsky ImageSR 2.0 BF16", "Kandinsky", render,
        (slot("image", "Image", "image"),
         slot("model", "Model", "diffusion_model"),
         slot("vae", "VAE", "vae"),
         choice("scale", "Scale", "2", (("1", "1× · Enhance"), ("2", "2×"), ("4", "4×"))),
         number("creativity", "Creativity", 4, minimum=0, maximum=8, step=1)),
        (("out", "Image", "image"),), category="Upscale", icon="↟", uses_checkpoint=True,
        description="Kandinsky ImageSR 2.0 · 4B BF16. 1× restores the original size. "
                    "Lower creativity preserves detail, higher values reinterpret it. Default 4. "
                    "Connect Load Diffusion Model and Load VAE. Uses full GPU with native CUDA BF16.",
    )
}
