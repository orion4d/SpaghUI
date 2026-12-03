from PIL import ImageFilter

from nodes import Node, NumberField


def process(params, image):
    return image.filter(ImageFilter.GaussianBlur(NODE.number(params, "radius")))


NODE = Node("Flou gaussien", "◌", "Image", process, fields={
    "radius": NumberField("Rayon (px)", 4, 0, 80, .5),
})
