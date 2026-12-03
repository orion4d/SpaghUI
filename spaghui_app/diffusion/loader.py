from utility_fields import choice, number, text, utility

from .values import QwenCheckpoint


def loader(name, kind, label, description):
    def load(path, vram, ram, memory_mode):
        return QwenCheckpoint.from_path(kind, path, vram, ram, memory_mode)

    return utility(name, "Models", load, (
        text("path", "VAE" if kind == "vae" else "Model", socket=False, maximum=4096),
        number("vram_budget", "VRAM budget (GiB)", 0, minimum=0, maximum=512, step=.5),
        number("ram_budget", "RAM budget (GiB)", 0, minimum=0, maximum=1024, step=.5),
        choice("memory_mode", "Memory mode", "dynamic", (
            ("dynamic", "Dynamic VRAM"), ("resident", "Full GPU"))),
    ), (("out", label, kind),), category="Diffusion", editor="checkpoint", icon="▰", volatile=True,
        description=description)
