import ctypes
import platform
from pathlib import Path

from PIL import Image

from nodes import Node, NumberField

LIBRARY = {
    "Windows": "curves.dll",
    "Darwin": "libcurves.dylib",
}.get(platform.system(), "libcurves.so")

try:
    curve_native = ctypes.CDLL(str(Path(__file__).with_name(LIBRARY))).apply_curve
    curve_native.argtypes = (ctypes.POINTER(ctypes.c_ubyte), ctypes.c_size_t,
                             ctypes.POINTER(ctypes.c_ubyte))
    curve_native.restype = None
except (OSError, AttributeError):
    curve_native = None


def process(params, image):
    gamma = NODE.number(params, "gamma")
    contrast = NODE.number(params, "contrast")
    table = [
        max(0, min(255, round(255 * (((value / 255) ** (1 / gamma) - .5) * contrast + .5))))
        for value in range(256)
    ]
    if curve_native is None:
        return image.point(table * 3 + list(range(256)))
    pixels = bytearray(image.tobytes())
    buffer = (ctypes.c_ubyte * len(pixels)).from_buffer(pixels)
    curve_native(buffer, len(pixels), (ctypes.c_ubyte * 256)(*table))
    return Image.frombytes("RGBA", image.size, bytes(pixels))


NODE = Node("Courbes", "∿", "Image", process, fields={
    "gamma": NumberField("Gamma", 1, .1, 5, .05),
    "contrast": NumberField("Contraste", 1, 0, 3, .05),
})
