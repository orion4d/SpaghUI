from nodes import ModelFiles, Node

from .inference import load_model, upscale


def process(params, image, *, model):
    return upscale(image, *model)


NODE = Node("Upscale PyTorch", "↟", "Upscale", process, models=ModelFiles(
    "PyTorch", "Modèle", (".pth",), "pytorch_directory", load_model.cache_clear,
))
