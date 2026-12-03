"""Read, apply and export 3D LUTs. The CUBE table has red as its fastest axis."""

from functools import lru_cache

import numpy as np
from PIL import Image
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import QhullError, cKDTree

from graph_values import Lut3D


@lru_cache(maxsize=8)
def read_cube(path, fingerprint):
    size = None
    minimum, maximum = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
    rows = []
    with path.open(encoding="utf-8-sig") as source:
        for line in source:
            parts = line.partition("#")[0].split()
            if not parts or parts[0] == "TITLE":
                continue
            key, *values = parts
            if key == "LUT_1D_SIZE":
                raise ValueError("This file must contain a single 3D LUT.")
            if key == "LUT_3D_SIZE":
                size = int(values[0]) if len(values) == 1 else 0
                if not 2 <= size <= 129:
                    raise ValueError("Invalid 3D LUT size (2 to 129).")
            elif key in {"DOMAIN_MIN", "DOMAIN_MAX", "LUT_3D_INPUT_RANGE"}:
                bounds = tuple(map(float, values))
                if key == "LUT_3D_INPUT_RANGE" and len(bounds) == 2:
                    minimum, maximum = (bounds[0],) * 3, (bounds[1],) * 3
                elif key == "DOMAIN_MIN" and len(bounds) == 3:
                    minimum = bounds
                elif key == "DOMAIN_MAX" and len(bounds) == 3:
                    maximum = bounds
                else:
                    raise ValueError("Invalid LUT domain.")
            elif len(parts) == 3 and size and len(rows) < size ** 3:
                rows.append(tuple(map(float, parts)))
            else:
                raise ValueError("Invalid CUBE file line.")
    if size is None or len(rows) != size ** 3 or not np.isfinite((minimum, maximum)).all() or any(
        a >= b for a, b in zip(minimum, maximum)
    ):
        raise ValueError("Invalid LUT dimensions or domain.")
    table = np.array(rows, dtype=np.float32).reshape(size, size, size, 3)
    if not np.isfinite(table).all():
        raise ValueError("The LUT table contains non-finite values.")
    return Lut3D(table, minimum, maximum)


def apply(image, lut, intensity=1, opacity=1, data_order="RGB", table_order="RGB"):
    if intensity == 0 or opacity == 0:
        return image
    table = lut.table if table_order == "RGB" else lut.table[..., ::-1]
    rgb = image.convert("RGB")
    output = Image.new("RGB", image.size)
    for top in range(0, image.height, 128):
        bottom = min(image.height, top + 128)
        raw = np.asarray(rgb.crop((0, top, image.width, bottom)), dtype=np.float32) / 255
        work = raw if data_order == "RGB" else raw[..., ::-1]
        scale = table.shape[0] - 1
        coords = np.clip((work - lut.minimum) / np.subtract(lut.maximum, lut.minimum), 0, 1) * scale
        axes = np.moveaxis(coords[..., ::-1], -1, 0)
        mapped = np.stack([map_coordinates(table[..., c], axes, order=1) for c in range(3)], axis=-1)
        if data_order == "BGR":
            mapped = mapped[..., ::-1]
        blended = raw + opacity * (np.clip(raw + intensity * (mapped - raw), 0, 1) - raw)
        output.paste(Image.fromarray(np.rint(blended * 255).astype(np.uint8)), (0, top))
    if "A" in image.getbands():
        output.putalpha(image.getchannel("A"))
    return output


def estimate(before, after, size, count, processing_scale, method, smoothing, anchoring):
    dimensions = tuple(max(1, round(side * processing_scale)) for side in before.size)
    source, target = (
        np.asarray(image.convert("RGB").resize(dimensions, Image.Resampling.BILINEAR), dtype=np.float32).reshape(-1, 3) / 255
        for image in (before, after)
    )
    if len(source) > count:
        indices = np.random.default_rng(0).choice(len(source), count, replace=False)
        source, target = source[indices], target[indices]
    unique, inverse, counts = np.unique(source, axis=0, return_inverse=True, return_counts=True)
    summed = np.stack([np.bincount(inverse, weights=target[:, i]) for i in range(3)], axis=-1)
    target = summed / counts[:, None]
    source = unique
    if anchoring:
        anchors = grid(5).reshape(-1, 3)
        distance, _ = cKDTree(source).query(anchors)
        use = distance > 1e-6
        source = np.concatenate((source, anchors[use]))
        target = np.concatenate((target, anchors[use]))
    queries = grid(size).reshape(-1, 3)
    tree = cKDTree(source)
    distance, indices = tree.query(queries, k=min(8 if method == "cubic" else 1, len(source)))
    if distance.ndim == 2:
        weights = 1 / np.maximum(distance, 1e-6) ** 3
        nearest = np.sum(target[indices] * weights[..., None], axis=1) / weights.sum(axis=1, keepdims=True)
        nearest[distance[:, 0] == 0] = target[indices[distance[:, 0] == 0, 0]]
    else:
        nearest = target[indices]
    if method == "linear" and len(source) >= 4:
        try:
            linear = LinearNDInterpolator(source.astype(np.float64), target)(queries)
            nearest = np.where(np.isfinite(linear), linear, nearest)
        except QhullError:
            pass
    if anchoring:
        nearest = nearest * (1 - anchoring) + queries * anchoring
    table = nearest.reshape(size, size, size, 3)
    if smoothing:
        table = gaussian_filter(table - grid(size), (smoothing * 2,) * 3 + (0,)) + grid(size)
    return Lut3D(np.clip(table, 0, 1).astype(np.float32))


def grid(size):
    axis = np.linspace(0, 1, size, dtype=np.float32)
    b, g, r = np.meshgrid(axis, axis, axis, indexing="ij")
    return np.stack((r, g, b), axis=-1)


def write(path, lut, format):
    n = lut.table.shape[0]
    with path.open("w", encoding="ascii", newline="\n") as file:
        if format == "cube":
            file.write(f"LUT_3D_SIZE {n}\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 1 1 1\n")
            np.savetxt(file, lut.table.reshape(-1, 3), fmt="%.7f")
        elif format == "3dl":
            file.write(" ".join(map(str, np.rint(np.linspace(0, 1023, n)).astype(int))) + "\n")
            table = lut.table.transpose(2, 1, 0, 3).reshape(-1, 3)
            np.savetxt(file, np.rint(table * 4095).astype(int), fmt="%d")
        else:
            file.write("CSPLUTV100\n3D\n\n" + "2\n0.0 1.0\n0.0 1.0\n" * 3 + f"\n{n} {n} {n}\n")
            np.savetxt(file, lut.table.reshape(-1, 3), fmt="%.7f")
