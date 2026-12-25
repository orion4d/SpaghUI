"""Encode job results for direct rendering, previews and queued downloads."""
import json
from uuid import uuid4

from PIL import Image

import imaging
import preview_cache
from color_models import display_image, model_of
from graph_values import ImageComparison, Series, json_value
from sound_values import Audio


def result_payload(value, preview, *, comparison_files=False, workflow=None):
    if isinstance(value, preview_cache.BatchPreview):
        if value.first is None:
            return "application/json; charset=utf-8", b'{"value":"The image batch is empty."}', {"X-Series-Length": "0"}
        content_type, body, headers = result_payload(value.first, preview, workflow=workflow)
        headers["X-Series-Length"] = str(value.length)
        if value.revision:
            headers["X-Preview-Revision"] = value.revision
        return content_type, body, headers
    if isinstance(value, ImageComparison):
        if comparison_files:
            boundary = f"orion-{uuid4().hex}"
            parts = []
            for name, image in (("a", value.a), ("b", value.b)):
                header = (f"--{boundary}\r\n"
                          f'Content-Disposition: form-data; name="{name}"; filename="{name}.png"\r\n'
                          "Content-Type: image/png\r\n\r\n")
                parts.extend((header.encode("ascii"), imaging.png(image, workflow), b"\r\n"))
            parts.append(f"--{boundary}--\r\n".encode("ascii"))
            return f"multipart/form-data; boundary={boundary}", b"".join(parts), {}
        from base64 import b64encode

        images = [b64encode(imaging.png(image, workflow)).decode("ascii") for image in (value.a, value.b)]
        return "application/json; charset=utf-8", json.dumps({"comparison": images}).encode(), {}
    if isinstance(value, Series):
        sample = value.item(0) if value.length else None
        if isinstance(sample, (Image.Image, ImageComparison, Audio)):
            content_type, body, headers = result_payload(sample, preview, comparison_files=comparison_files,
                                                         workflow=workflow)
            return content_type, body, {**headers, "X-Series-Length": str(value.length)}
        items = [sample, *(value.item(index) for index in range(1, min(value.length, 100)))] if value.length else []
        return "application/json; charset=utf-8", json.dumps(
            {"value": [json_value(item) for item in items], "total": value.length}, allow_nan=False
        ).encode(), {"X-Series-Length": str(value.length)}
    if isinstance(value, Image.Image):
        width, height = value.size
        model = model_of(value)
        value = display_image(value)
        if preview:
            value = value.copy()
            value.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
        headers = {"X-Image-Size": f"{width} x {height}"}
        if model:
            headers["X-Color-Model"] = model
        return "image/png", imaging.png(value, workflow), headers
    if isinstance(value, Audio):
        return "audio/wav", value.wav(), {"X-Audio-Info": f"{value.rate} Hz / {value.samples.shape[1] / value.rate:.2f} s"}
    return "application/json; charset=utf-8", json.dumps({"value": json_value(value)}, allow_nan=False).encode(), {}
