"""RGB control maps can be previewed, saved or passed to Apply ControlNet."""
from hashlib import sha256

from PIL import Image

from utility_fields import number, slot, text, utility

from ..paths import resolve_weights

MODE_KEY = "_spaghui_control_mode"
DEPTH = "controlnet_aux/depth_anything_v2_small.safetensors"
POSE = "controlnet_aux/vitpose-base-simple.safetensors"
SEGMENT = "controlnet_aux/upernet_convnext_base.safetensors"
_MAP_LIMIT = 16 * 1024**2  # One packed RGB map per learned preprocessor, 48 MiB total.


def output(image, mode):
    rgb = image.convert("RGB")
    rgb.info[MODE_KEY] = mode
    return rgb, rgb.width, rgb.height


def canny(image, lower, upper):
    from nodes.canny_edge_detection import process
    if lower >= upper:
        raise ValueError("Canny Lower threshold must be below Upper threshold.")
    return output(process(image, lower, upper), "canny")


def lineart(image, radius, contrast):
    """Compare local ink density to paper brightness. White strokes on black."""
    import cv2
    import numpy as np

    # A local, positive luminance difference keeps thin dark strokes intact.
    grey = np.asarray(image.convert("L"), dtype=np.float32)
    smooth = cv2.GaussianBlur(grey, (0, 0), sigmaX=radius)
    ink = np.maximum(0., smooth - grey)
    ink *= contrast
    return output(Image.fromarray(ink.clip(0, 255).astype(np.uint8)), "lineart")


def _signature(file):
    stat = file.stat()
    return file, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _learned_map(hint, mode):
    hint.info[MODE_KEY] = mode
    return hint, hint.width, hint.height


def learned(mode):
    # Keep only immutable CPU data. Do not retain the input, checkpoint callback or encoder.
    cached = None

    def process(image, path, *, checkpoint):
        nonlocal cached
        checkpoint()
        file = resolve_weights(path, "controlnet_aux")
        if file.suffix.lower() != ".safetensors" or not file.is_file():
            raise ValueError(f"Missing {mode} weights · {file.name}. Download them in Models → ControlNet.")
        key = None
        if image.width * image.height * 3 <= _MAP_LIMIT:
            rgb = image if image.mode == "RGB" else image.convert("RGB")
            key = _signature(file), image.size, sha256(rgb.tobytes()).digest()
            del rgb
            checkpoint()
            entry = cached
            if entry is not None and entry[0] == key:
                hint = Image.frombytes("RGB", image.size, entry[1])
                checkpoint()
                return _learned_map(hint, mode)

        if mode == "openpose":
            from .pose import pose as extract
        elif mode == "depth":
            from .semantic import depth as extract
        else:
            from .semantic import segmentation as extract
        result = extract(image, file, checkpoint)
        checkpoint()
        hint = result.convert("RGB")
        if key is not None and hint.size == image.size and _signature(file) == key[0]:
            cached = key, hint.tobytes()
        return _learned_map(hint, mode)
    return process


def preprocessor(name, operation, settings, description, *, weights=None):
    if weights:
        settings = (text("path", "Weights", weights, socket=False, maximum=4096),)
    return utility(
        "ControlNet · " + name, "ControlNet", operation, (slot("image", "Image", "image"), *settings),
        (("out", "Control image", "image"), ("width", "Width", "number"), ("height", "Height", "number")),
        category="Diffusion", icon="◎", uses_checkpoint=bool(weights), volatile=bool(weights),
        description=description,
    )


NODES = {
    "controlnet_canny": preprocessor("Canny", canny, (
        number("lower", "Lower threshold", 100, minimum=0, maximum=1020, step=1),
        number("upper", "Upper threshold", 200, minimum=1, maximum=1020, step=1),
    ), "Extract thin white edges using the native Canny filter. No weights needed."),
    "controlnet_lineart": preprocessor("Lineart", lineart, (
        number("radius", "Radius", 5., minimum=.3, maximum=16, step=.1),
        number("contrast", "Contrast", 5., minimum=.1, maximum=20, step=.1),
    ), "Extract light strokes on black using local contrast. No weights needed."),
    "controlnet_depth": preprocessor("Depth", learned("depth"), (),
        "Relative depth from Depth Anything V2 Small. Near objects are light.", weights=DEPTH),
    "controlnet_openpose": preprocessor("OpenPose", learned("openpose"), (),
        "ViTPose body skeleton in OpenPose colors. Use a single visible subject.", weights=POSE),
    "controlnet_segmentation": preprocessor("Segmentation", learned("segmentation"), (),
        "UPerNet ConvNeXt Base semantic segmentation with the ADE20K palette.", weights=SEGMENT),
}
