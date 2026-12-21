"""A single file, three ordinary component handles. No tensors in the graph."""

from dataclasses import replace

from diffusion.extensions import get_backend
from diffusion.values import QwenCheckpoint
from utility_fields import choice, number, text, utility


def load(path, vram, ram, memory_mode):
    model = QwenCheckpoint.from_path("diffusion_model", path, vram, ram, memory_mode)
    clip = replace(model, kind="text_encoder")
    vae = replace(model, kind="vae")
    # Families opt in. A backend can share a text encoder or a VAE with
    # another family without changing this loader or the workflow format.
    backend = get_backend(model.family)
    pairs = getattr(backend, "checkpoint_components", ())
    if not pairs or (clip.family, vae.family) not in pairs:
        raise ValueError(
            f"{model.path.name} is not a supported all-in-one checkpoint. "
            "Choose a complete checkpoint or connect the separate model, text encoder and VAE loaders."
        )
    return model, clip, vae


NODE = utility(
    "Load Checkpoint (All-in-One)", "Models", load,
    (
        text("path", "Checkpoint", socket=False, maximum=4096),
        number("vram_budget", "VRAM budget (GiB)", 0, minimum=0, maximum=512, step=.5),
        number("ram_budget", "RAM budget (GiB)", 0, minimum=0, maximum=1024, step=.5),
        choice("memory_mode", "Memory mode", "dynamic", (
            ("dynamic", "Dynamic VRAM"), ("resident", "Full GPU"))),
    ),
    (("out", "Model", "diffusion_model"), ("clip", "CLIP", "text_encoder"), ("vae", "VAE", "vae")),
    category="Diffusion", editor="checkpoint", icon="▰", volatile=True,
    description="Select one complete .safetensors file from diffusion_models or Browse. "
                "Connect Model to KSampler, CLIP to the text encoders and VAE to the image decoder.",
)
