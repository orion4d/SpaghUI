"""SAM 3.1 image selection and video tracking nodes for SpaghUI."""

from dataclasses import replace

from utility_fields import choice, control, flag, number, slot, text, utility

WEIGHTS = "segmentation/sam3.1_multiplex_fp16.safetensors"
WEB_MODULES = {"sam31_interactive": "interactive.js", "sam31_video": "video.js"}


def _model():
    return (
        text("path", "Weights", WEIGHTS, socket=False, maximum=4096),
        choice("device", "Device", "auto", (("auto", "Auto"), ("cuda", "CUDA"), ("cpu", "CPU"))),
    )


def _concept():
    return (
        text("prompt", "Prompt", "person", maximum=512, accepts_number=False),
        number("threshold", "Confidence", .5, minimum=.01, maximum=.99, step=.01),
        choice("order", "Order by", "score", (
            ("score", "Confidence"), ("area", "Largest first"), ("x", "Left to right"))),
        number("index", "Object (0 = all)", 0, minimum=0, maximum=200, step=1),
    )


def _edges():
    return (
        number("expand", "Grow / shrink (px)", 0, minimum=-64, maximum=64, step=1),
        number("feather", "Feather (px)", 0, minimum=0, maximum=64, step=.5),
        flag("invert", "Invert mask", socket=False),
    )


def _image(image, *args, checkpoint):
    from .images import segment
    return segment(image, *args, check=checkpoint)


def _interactive(image, *args, checkpoint, node_context=None):
    from .images import interactive
    return interactive(image, *args, check=checkpoint, context=node_context)


def _video(*args, checkpoint):
    from .video import track
    return track(*args, check=checkpoint)


def _node(name, operation, inputs, outputs, description, **options):
    return utility(name, "Segmentation", operation, inputs, outputs, category="Image", icon="◉",
                   description=description, uses_checkpoint=True, volatile=True, **options)


_IMAGE = slot("image", "Image", "image")
_OUTPUTS = (
    ("out", "Mask", "image"), ("cutout", "Cutout", "image"), ("preview", "Preview", "image"),
    ("x", "Box X", "number"), ("y", "Box Y", "number"),
    ("width", "Box width", "number"), ("height", "Box height", "number"),
    ("count", "Object count", "number"), ("score", "Score", "number"),
)

NODES = {
    "sam31_image": _node(
        "SAM 3.1 Image", _image, (_IMAGE, *_model(), *_concept(), *_edges()), _OUTPUTS,
        "Separate English descriptions with commas. Prefix an object with - to remove it, "
        "e.g. person, wine glass, -hat. Object 0 combines all matches, 1 selects the first "
        "across included descriptions. Count is the total before selection and exclusions. "
        "The box encloses the output mask in original pixels.",
    ),
    "sam31_interactive": replace(_node(
        "SAM 3.1 Interactive", _interactive, (
            _IMAGE, *_model(),
            control("selection", "Selection", "text", "", socket=False, hidden=True, maximumLength=24576),
            flag("refine", "Refine selection", socket=False),
            *_edges(),
        ), _OUTPUTS,
        "Each rectangle and each included point outside all rectangles selects an object. "
        "Points inside a rectangle refine it. In overlaps the smallest rectangle takes priority. "
        "A free exclusion adjusts the nearest selection. All masks are combined. "
        "Object count treats near-identical masks (at least 95% intersection over union) as one.",
    ), uses_node_context=True),
    "sam31_video": _node(
        "SAM 3.1 Video", _video, (
            slot("images", "Video / Frames", "video", optional=True, accepts=("video", "image")),
            slot("mask", "First frame mask", "image", optional=True),
            choice("source_mode", "File source", "auto",
                   (("auto", "Auto · Browse first"), ("local", "Local filename"))),
            control("file", "Video file", "file", "", socket=False, accept=".mp4,.mov,.mkv,.webm,.avi,.m4v"),
            text("local_video", "Local filename", "", socket=False, maximum=255),
            number("fps", "Sequence FPS", 24, minimum=1, maximum=120),
            *_model(), *_concept(), *_edges(),
        ), (
            ("out", "Mask frames", "image"), ("cutout", "Cutout frames", "image"),
            ("preview", "Preview frames", "image"), ("fps", "FPS", "number"),
            ("count", "Frame count", "number"), ("objects", "Tracked objects", "number"),
        ),
        "Separate English descriptions with commas, e.g. person, wine glass. Object 0 tracks all "
        "matches (up to 16), other numbers pick one across all descriptions. A minus sign excludes "
        "a region on the first frame only. A connected first-frame mask tracks one group "
        "and overrides text. Connected frames take priority over files. For large clips use a filename "
        "in data/inputs/SAM31. File FPS is automatic. Connect frames and FPS to Build Video.",
        collects=True,
    ),
}
