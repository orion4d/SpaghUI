from PIL import Image, ImageOps

from nodes import Node


def process(params, image):
    gray = ImageOps.grayscale(image)
    return Image.merge("RGBA", (gray, gray, gray, image.getchannel("A")))


NODE = Node("Niveaux de gris", "◐", "Image", process)
