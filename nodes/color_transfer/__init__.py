from local_nodes import define


import cv2
import numpy as np
from raster import image_from, pixels


def process(image, reference, algorithm, space, overflow, reciprocal):
    source = pixels(image, "RGB")
    target = pixels(reference, "RGB")
    lab = space == "L*a*b*"
    if lab:
        source = cv2.cvtColor(source, cv2.COLOR_RGB2Lab)
        target = cv2.cvtColor(target, cv2.COLOR_RGB2Lab)
    shape = source.shape
    source, target = source.reshape(-1, 3), target.reshape(-1, 3)
    center, desired = source.mean(axis=0), target.mean(axis=0)
    if algorithm == "linear_histogram":
        percentiles = np.linspace(0, 100, 129)
        a, b = np.percentile(source, percentiles, axis=0), np.percentile(target, percentiles, axis=0)
        result = np.column_stack([np.interp(source[:, k], a[:, k], b[:, k]) for k in range(3)])
    elif algorithm == "principal_color" and min(len(source), len(target)) > 1:
        def covariance_root(values, inverse=False):
            eig, vec = np.linalg.eigh(np.cov(values, rowvar=False))
            root = np.maximum(eig, 1e-5) ** (-.5 if inverse else .5)
            return (vec * root) @ vec.T
        result = (source - center) @ covariance_root(source, True) @ covariance_root(target) + desired
    else:
        a, b = source.std(axis=0), target.std(axis=0)
        factor = np.divide(b if reciprocal else a, a if reciprocal else b,
                           out=np.zeros_like(a), where=(a if reciprocal else b) > 1e-6)
        result = (source - center) * factor + desired
    result = result.reshape(shape).astype(np.float32)
    if lab:
        result = cv2.cvtColor(result, cv2.COLOR_Lab2RGB)
    if overflow == 0:
        low, high = min(0, result.min()), max(1, result.max())
        result = (result - low) / (high - low)
    output = image_from(result)
    if image.mode == "RGBA":
        output.putalpha(image.getchannel("A"))
    return output


NODE = define(__file__, process)
