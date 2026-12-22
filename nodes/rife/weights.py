"""RIFE checkpoint metadata shared by model discovery and inference."""


def _layout(widths, features):
    specs = {}

    def kernel(name, rows, columns, side=3):
        specs[name + ".weight"] = (rows, columns, side, side)
        specs[name + ".bias"] = (columns if side == 4 else rows,)

    for layer in range(3):
        kernel(f"encode.cnn{layer}", 16, 16 if layer else 3)
    kernel("encode.cnn3", 16, features, 4)
    for index, width in enumerate(widths):
        prefix = f"blocks.{index}."
        kernel(prefix + "conv0.0.0", width // 2, 7 + features * 2 + (13 if index else 0))
        kernel(prefix + "conv0.1.0", width, width // 2)
        for i in range(8):
            part = prefix + f"convblock.{i}."
            kernel(part + "conv", width, width)
            specs[part + "beta"] = (1, width, 1, 1)
        kernel(prefix + "lastconv.0", width, 52, 4)
    return specs


_STANDARD = (192, 128, 96, 64, 32)
_LAYOUTS = (_layout(_STANDARD, 4), _layout(_STANDARD, 16),
            _layout((192, 128, 96, 64, 24), 4), _layout((384, 256, 192, 128, 64), 4))


def supported(src):
    """Inspect only the SafeTensors header, including the complete layer layout."""
    shapes = {}
    for key in src.keys():
        item = src.get_slice(key)
        dtype = item.get_dtype()
        if dtype not in ("F64", "F32", "F16", "BF16") and not dtype.startswith("F8_"):
            return False
        shapes[key] = tuple(item.get_shape())
    return shapes in _LAYOUTS


def available(path):
    from safetensors import safe_open, SafetensorError
    try:
        if not path.is_file():
            return False
        # safe_open also checks that the file covers every declared byte range.
        # Header inspection does not import torch or materialize the weights.
        with safe_open(str(path), framework="np") as src:
            return supported(src)
    except (OSError, SafetensorError, ValueError):
        return False
