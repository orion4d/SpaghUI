from diffusion import qwen_runtime
from utility_fields import number, slot, utility


def sample(models, positive, negative, latent, seed, cfg, *, checkpoint):
    return qwen_runtime().sample(models, positive, negative() if cfg > 1 else None, latent, seed, cfg, checkpoint)


NODE = utility("Qwen Turbo Sampler", "Sampling", sample, (
    slot("models", "Models", "diffusion_models", accepts=("diffusion_models", "diffusion_model")),
    slot("positive", "Positive", "conditioning"),
    slot("negative", "Negative", "conditioning", optional=True, lazy=True), slot("latent", "Latent", "latent"),
    number("seed", "Seed", 415620, minimum=0, maximum=9007199254740991, step=1),
    number("cfg", "CFG", 1, minimum=1, maximum=20, step=.05),
), (("out", "Latent", "latent"),), category="Diffusion", icon="◈", volatile=True, uses_checkpoint=True,
    description="Runs Euler with the Qwen Image 2.1 Turbo eight-step schedule. Set CFG to 1 to skip negative conditioning.")
