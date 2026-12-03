from nodes import Node


def process(params, image):
    return image


NODE = Node("Prévisualisation", "◉", "Entrées et sorties", process, terminal=True, editor="preview",
            collects=True, preserve_mode=True, preserve_color_model=True)
