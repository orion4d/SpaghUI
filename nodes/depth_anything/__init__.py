"""Image and video depth maps for the native SpaghUI graph."""

from dataclasses import replace
from functools import lru_cache

from graph_values import Series
from utility_fields import choice, control, flag, number, slot, text, utility

V2 = "depth_anything/v2/depth_anything_v2_small.safetensors"
V3 = "depth_anything/v3/da3-small.safetensors"
VIDEO = "depth_anything/video/video_depth_anything_vits.safetensors"


def _settings(weights, resolution, sizes, *, image=False):
    da3 = (
        choice("resize_by", "Resize by", "long", (("long", "Long side"), ("short", "Short side"))),
        choice("exposure", "Input exposure", "auto", (
            ("auto", "Auto"), ("original", "Original"), ("equalize", "Equalize"),
        )),
        choice("depth_scale", "Depth scale", "percentile", (
            ("percentile", "Percentile 1–99%"), ("minmax", "Min–max"), ("inverse", "Inverse depth"),
        )),
    ) if weights == V3 else ()
    levels = (
        number("depth_black", "Depth black (%)", 0, minimum=0, maximum=99, step=1),
        number("depth_white", "Depth white (%)", 100, minimum=1, maximum=100, step=1),
        number("depth_gamma", "Depth gamma", 1, minimum=.1, maximum=5, step=.05),
        number("depth_edges", "Depth edge refine (%)", 0, minimum=0, maximum=100, step=1),
    ) if image else ()
    modes = (
        choice("mask_mode", "Mask mode", "range", (
            ("auto", "Auto foreground"), ("range", "Depth range"),
        )),
    ) if image else ()
    return (
        text("path", "Weights", weights, socket=False, maximum=4096),
        choice("resolution", "Inference size", str(resolution), [(str(n), str(n)) for n in sizes]),
        choice("device", "Device", "auto", (("auto", "Auto"), ("cuda", "CUDA"), ("cpu", "CPU"))),
        *da3, *levels,
        flag("invert_depth", "Invert depth", socket=False),
        *modes,
        number("mask_min", "Mask min (%)", 15 if image else 50, minimum=0, maximum=100, step=1),
        number("mask_max", "Mask max (%)", 100, minimum=0, maximum=100, step=1),
        number("softness", "Mask softness (%)", 5, minimum=0, maximum=100, step=1),
        flag("invert_mask", "Invert mask", socket=False),
    )


def _with_mask_range(node):
    def process(params, image, *linked, node_context=None, **context):
        *levels, minimum, maximum, softness = linked
        if params.get("mask_mode") == "auto":
            # Leave both linked branches untouched, including their sequence lengths.
            return node.process(dict(params, mask_min=0, mask_max=100), image, *levels, None, None, softness, **context)

        limits = tuple(value() if callable(value) else value for value in (minimum, maximum))
        lengths = {value.length for value in limits if isinstance(value, Series)}
        if not lengths:
            return node.process(params, image, *levels, *limits, softness, **context)
        if len(lengths) != 1:
            raise ValueError("Connected sequences must have the same length.")

        # SpaghUI maps image/softness sequences itself. Only a sequence supplied
        # solely by lazy range controls needs mapping here. Share each result.
        @lru_cache(maxsize=1)
        def item(index):
            pair = (v.item(index) if isinstance(v, Series) else v for v in limits)
            return node.process(params, image, *levels, *pair, softness, **context)

        length, = lengths
        return {key: Series(length, lambda i, key=key: item(i)[key]) for key, _ in node.outputs}

    # Lazy thresholds are absent from the initial graph key. Include the node ID
    # so downstream filters cannot reuse another branch's mask or cutout.
    return replace(node, process=process, lazy_ports=frozenset(("mask_min", "mask_max")),
                   uses_node_context=True)


def _image_node(name, weights, resolution, sizes):
    def process(image, path, size, device, *args, checkpoint):
        from .images import estimate
        if weights == V2:
            args = ("long", "original", "inverse", *args)
        return estimate(name, image, path, size, device, *args, check=checkpoint)

    hint = ("Auto exposure lifts deep shadows for inference only. Original keeps the input unchanged. "
            "Short side uses more memory. Depth scale selects the map used for manual ranges. "
            if weights == V3 else "")
    node = utility(
        name, "Depth", process, (slot("image", "Image", "image"), *_settings(weights, resolution, sizes, image=True)),
        (("out", "Depth", "image"), ("mask", "Mask", "image"), ("cutout", "Cutout", "image"),
         ("width", "Width", "number"), ("height", "Height", "number")),
        category="Image", icon="◒", uses_checkpoint=True, volatile=True,
        description=f"{name} · Browse for local weights. Relative depth at the input size. {hint}"
                    "Black, white, gamma, edge refinement and inversion affect only the Depth output. "
                    "Auto foreground separates depth planes. Depth range selects from far (0%) to near (100%).",
    )
    return _with_mask_range(node)


def _video(images, mode, upload, local, *args, checkpoint):
    from .video import estimate
    return estimate(images, upload if mode == "auto" else "", local, *args, check=checkpoint)


NODES = {
    "depth_anything_v2": _image_node("Depth Anything V2", V2, 518, (252, 392, 518, 700)),
    "depth_anything_3": _image_node("Depth Anything 3", V3, 504, (252, 378, 504, 756, 1008)),
    "video_depth_anything": utility(
        "Video Depth Anything", "Depth", _video, (
            slot("images", "Video / Frames", "video", optional=True, accepts=("video", "image")),
            choice("source_mode", "File source", "auto",
                   (("auto", "Auto · Browse first"), ("local", "Local filename"))),
            control("file", "Video file", "file", "", socket=False, accept=".mp4,.mov,.mkv,.webm,.avi,.m4v"),
            text("local_video", "Local filename", "", socket=False, maximum=255),
            number("fps", "Sequence FPS", 24, minimum=1, maximum=120),
            *_settings(VIDEO, 518, (252, 392, 518)),
        ), (("out", "Depth frames", "image"), ("mask", "Mask frames", "image"),
            ("fps", "FPS", "number"), ("count", "Frame count", "number")),
        category="Image", icon="◒", collects=True, uses_checkpoint=True, volatile=True,
        description="Temporal depth with a shared range across the video. Connected input takes priority. "
                    "Auto uses the browsed file (up to 32 MiB) first, then the local filename. Choose "
                    "Local filename to use data/inputs/DepthAnything even when a file was uploaded. "
                    "File FPS is automatic. Mask range is far (0%) to near (100%). "
                    "Connect Depth frames and FPS to Build Video.",
    ),
}
