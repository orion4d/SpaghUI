from PIL import Image

from nodes import Node, NumberField


def process(params, first, second):
    if first.size != second.size:
        raise ValueError("Both images must have the same dimensions.")
    return Image.blend(first, second, NODE.number(params, "amount"))


NODE = Node("Mélange", "⊕", "Image", process, ports=(("a", "Image A"), ("b", "Image B")), fields={
    "amount": NumberField("Dosage de B", .5, 0, 1, .05),
})
