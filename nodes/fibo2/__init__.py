"""FIBO 2.0 native nodes. Expensive inference dependencies are loaded on demand."""
from dataclasses import replace
from utility_fields import slot, choice, number, text, utility

MAX_IMAGES = 16


def build(turbo):
    def generate(*args, checkpoint):
        from diffusion.fibo2.runtime import run
        # Keep socket numbers for instructions even when an upstream source is muted.
        slots = tuple(i for i, im in enumerate(args[:MAX_IMAGES], 1) if im is not None)
        images = [args[i-1] for i in slots]
        dit, encoder, vae, mask, prompt, mode, width, height, seed, *extra = args[MAX_IMAGES:]
        negative, steps, cfg = ("", 4, 1.) if turbo else extra
        return run(dit, encoder, vae, prompt, negative, int(width), int(height), seed,
                   images, mask, mode=="reference", turbo, steps, cfg, checkpoint, slots)

    variant = "Edit Turbo" if turbo else "Dev"
    controls = [
        *(slot(f"image{i}", f"Reference {i}", "image", optional=True) for i in range(1, MAX_IMAGES+1)),
        slot("dit", "Diffusion Model", "diffusion_model"),
        slot("encoder", "Qwen3-VL 4B · BF16 / INT8", "text_encoder"),
        slot("vae", "FLUX.2 VAE", "vae"),
        slot("mask", "Edit mask (white)", "image", optional=True),
        text("prompt", "Prompt / instruction / VGL" if turbo else "Prompt / VGL", multiline=True),
        choice("size_mode", "Output size", "reference",
               (("reference", "Auto · first reference (~1 MP)"), ("manual", "Manual"))),
        number("width", "Width", 1024, minimum=64, maximum=8192, step=16),
        number("height", "Height", 1024, minimum=64, maximum=8192, step=16),
        number("seed", "Seed", 42, minimum=0, maximum=2**53-1, step=1)]
    if not turbo:
        controls.extend([text("negative", "Negative prompt", multiline=True),
                         number("steps", "Steps", 50, minimum=1, maximum=200, step=1),
                         number("cfg", "CFG", 5., minimum=1., maximum=20., step=.1)])
    summary = ("Edit with references or generate from text only (experimental). Euler 4 steps, CFG 1. " if turbo else
               "Text-to-image or edit with references. Euler, Simple schedule. ")
    node = utility("FIBO 2.0 "+variant, "FIBO 2.0", generate, tuple(controls),
                   (("out", "Image", "image"),), category="Diffusion", icon="T", editor="text",
                   uses_checkpoint=True, volatile=True,
                   description=summary+"BF16 or INT8 ConvRot. White mask regions are greyed before editing a single reference. Auto size applies only with references.")
    return replace(node, dynamic_port_pattern=r"^image(?<index>\d+)$", compact_dynamic_ports=True)


NODES = {"fibo2_dev": build(False), "fibo2_edit_turbo": build(True)}
