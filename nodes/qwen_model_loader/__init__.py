from diffusion.values import QwenModels
from utility_fields import number, slot, text, utility


def load(directory, path, vram, ram):
    return QwenModels.from_directory(directory or path.strip(), vram, ram)


NODE = utility("Qwen Model Loader", "Models", load, (
    slot("directory", "Models directory", "directory", optional=True),
    text("path", "Models root", socket=False, maximum=4096),
    number("vram_budget", "VRAM budget (GiB)", 0, minimum=0, maximum=512, step=.5),
    number("ram_budget", "RAM budget (GiB)", 0, minimum=0, maximum=1024, step=.5),
), (("out", "Models", "diffusion_models"),), category="Diffusion", editor="directory", icon="▰", volatile=True,
    description="Loads Qwen 2.1 Turbo from the project's models directory by default. Browse to use another directory.")
