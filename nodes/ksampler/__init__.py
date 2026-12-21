from diffusion import qwen_runtime
from diffusion.sampling import SAMPLERS, SCHEDULERS
from utility_fields import choice, number, slot, utility


def sample(model, positive, negative, latent, seed, steps, cfg, sampler_name, scheduler, denoise, *, checkpoint):
    if denoise <= 0:
        checkpoint()
        return latent
    if prepare := getattr(model, "for_full_frame", None):
        model = prepare()
    return qwen_runtime().sample(model, positive, negative() if cfg != 1 else None, latent, seed, cfg, checkpoint,
                                 steps=steps, sampler_name=sampler_name, scheduler=scheduler, denoise=denoise)


NODE = utility("KSampler", "Sampling", sample, (
    slot("model", "Model", "diffusion_model", accepts=("diffusion_model", "diffusion_models")),
    slot("positive", "Positive", "conditioning"),
    slot("negative", "Negative", "conditioning", optional=True, lazy=True),
    slot("latent", "Latent image", "latent"),
    number("seed", "Seed", 415620, minimum=0, maximum=2 ** 53 - 1, step=1),
    number("steps", "Steps", 8, minimum=1, maximum=150, step=1),
    number("cfg", "CFG", 1, minimum=0, maximum=30, step=.05),
    choice("sampler_name", "Sampler", "euler", tuple((name, name) for name in SAMPLERS)),
    choice("scheduler", "Scheduler", "turbo", tuple((name, name) for name in SCHEDULERS)),
    number("denoise", "Denoise", 1, minimum=0, maximum=1, step=.01),
), (("out", "Latent", "latent"),), category="Diffusion", icon="◈", volatile=True, uses_checkpoint=True,
    description="Samples SDXL, FLUX.2 Klein, Qwen Image 2.1, Krea 2, Z-Image, MOSS-Image or SeedVR2. SDXL Base: Euler, Euler Ancestral or Heun. Klein: Euler, Simple, 4 steps, CFG 1. MOSS SFT: Euler, Simple, 40 steps, CFG 3. Z-Image Turbo: Euler, Simple, 8 steps, CFG 1. Use VAE Encode and Denoise below 1 for img2img.")
