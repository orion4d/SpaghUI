"""Native ERNIE-Image nodes, with lazy engine imports."""
from utility_fields import slot, number, text, utility


def prompt_fields():
    return (text("prompt", "Prompt", multiline=True),
            number("width", "Width", 1024, minimum=64, maximum=4096, step=16),
            number("height", "Height", 1024, minimum=64, maximum=4096, step=16))


def generator(turbo):
    def generate(dit, encoder, vae, prompt, width, height, seed, steps, negative="", cfg=1., *, checkpoint):
        from diffusion.ernie_image.runtime import run
        return run(dit, encoder, vae, prompt, negative, width, height, seed, steps, cfg, turbo, checkpoint)

    controls = [
        slot("dit", "Diffusion Model", "diffusion_model"),
        slot("encoder", "Ministral 3B · BF16 / INT8", "text_encoder"),
        slot("vae", "FLUX.2 VAE", "vae"),
        *prompt_fields(),
        number("seed", "Seed", 42, minimum=0, maximum=2**53-1, step=1),
        number("steps", "Steps", 8 if turbo else 20, minimum=1, maximum=200, step=1)]
    if not turbo:
        controls.extend([text("negative", "Negative prompt", multiline=True),
                         number("cfg", "CFG", 4., minimum=1., maximum=20., step=.1)])
    return utility("ERNIE-Image Turbo" if turbo else "ERNIE-Image Base", "ERNIE-Image", generate,
                   tuple(controls), (("out", "Image", "image"),), category="Diffusion", icon="T",
                   editor="text", uses_checkpoint=True, volatile=True,
                   description=("Turbo · BF16 · Euler, Simple schedule, CFG 1." if turbo else
                                "Base · BF16 or INT8 ConvRot · Euler, Simple schedule."))


def enhance(encoder, prompt, width, height, limit, *, checkpoint):
    from diffusion.ernie_image.runtime import enhance as rewrite
    return rewrite(encoder, prompt, width, height, limit, checkpoint)


NODES = {
    "ernie_image": generator(False),
    "ernie_image_turbo": generator(True),
    "ernie_image_prompt_enhancer": utility(
        "ERNIE-Image Prompt Enhancer", "ERNIE-Image", enhance,
        (slot("encoder", "Prompt Enhancer", "text_encoder"), *prompt_fields(),
         number("limit", "Max new tokens", 256, minimum=1, maximum=1024, step=1)),
        (("out", "Prompt", "text"),), category="Diffusion", icon="T", editor="text",
        uses_checkpoint=True, volatile=True,
        description="Optional. Load ernie-image-prompt-enhancer.safetensors and connect the output to Prompt."),
}
