from nodes import ModelFiles, Node

from .inference import load_engine, upscale


def process(params, image, *, model):
    return upscale(image, *model)


NODE = Node("Upscale TensorRT", "↟", "Upscale", process, models=ModelFiles(
    "TensorRT", "Moteur", (".engine", ".plan", ".trt"), "models_directory", load_engine.cache_clear,
))
