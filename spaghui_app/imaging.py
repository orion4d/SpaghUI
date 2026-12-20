import base64
import io
import json
import zlib

from PIL import Image, ImageOps, PngImagePlugin

from color_models import CMYK_ALPHA, COLOR_MODEL, display_image, rgb_from_profile


MAX_IMAGE_PIXELS = 40_960_000


def decode(data):
    return read_image(io.BytesIO(data))


def read_image(file):
    with Image.open(file) as source:
        if source.width * source.height > MAX_IMAGE_PIXELS:
            raise ValueError("Image is too large (40.96 megapixels maximum).")
        oriented = ImageOps.exif_transpose(source)
        oriented.info.pop(COLOR_MODEL, None)
        oriented.info.pop(CMYK_ALPHA, None)
        if oriented.mode == "CMYK":
            return oriented
        if oriented.mode == "LAB":
            return display_image(oriented)
        if "transparency" in oriented.info or oriented.mode in {"RGBA", "LA", "PA"}:
            result = oriented.convert("RGBA")
        elif oriented.mode.startswith("I;16"):
            result = oriented.convert("I").point(lambda sample: sample / 257 + .5).convert("L")
        elif oriented.mode in {"1", "L"}:
            result = oriented.convert("L")
        else:
            result = oriented.convert("RGB")
        if result.info.get("icc_profile"):
            rgb = rgb_from_profile(result.convert("RGB") if result.mode == "RGBA" else result)
            if rgb is not None:
                if result.mode == "RGBA":
                    rgb.putalpha(result.getchannel("A"))
                return rgb.convert("L") if result.mode == "L" else rgb
        result.info.pop("icc_profile", None)
        return result


WORKFLOW_LIMIT = 512 * 1024
EXIF_WORKFLOW = b"ASCII\x00\x00\x00Orion4D:"


def workflow_metadata(workflow, format_name="PNG"):
    if workflow is None:
        return {}
    graph = json.dumps(workflow, ensure_ascii=format_name == "TIFF", separators=(",", ":"), allow_nan=False)
    raw = graph.encode("utf-8")
    if len(raw) > WORKFLOW_LIMIT:
        raise ValueError("The embedded workflow exceeds 512 KB.")
    if format_name == "PNG":
        info = PngImagePlugin.PngInfo()
        info.add_itxt("workflow", graph, zip=True)
        return {"pnginfo": info}
    if format_name == "TIFF":
        return {"tiffinfo": {270: graph}}
    encoded = EXIF_WORKFLOW + base64.b64encode(zlib.compress(raw))
    if format_name == "JPEG" and len(encoded) > 64_000:
        raise ValueError("This workflow is too large for JPEG metadata. Select PNG to embed it.")
    exif = Image.Exif()
    exif[37510] = encoded
    return {"exif": exif.tobytes()}


def read_workflow(image):
    data = image.info.get("workflow")
    if image.format == "TIFF":
        data = image.tag_v2.get(270)
    elif image.format in {"JPEG", "WEBP"}:
        encoded = image.getexif().get(37510)
        if isinstance(encoded, bytes) and encoded.startswith(EXIF_WORKFLOW):
            decompressor = zlib.decompressobj()
            try:
                raw = decompressor.decompress(base64.b64decode(encoded[len(EXIF_WORKFLOW):], validate=True), WORKFLOW_LIMIT + 1)
                if decompressor.eof and len(raw) <= WORKFLOW_LIMIT:
                    data = raw.decode("utf-8")
            except (ValueError, zlib.error) as exc:
                raise ValueError("The embedded workflow metadata is damaged.") from exc
    if not isinstance(data, str) or len(data.encode("utf-8")) > WORKFLOW_LIMIT:
        raise ValueError("This image does not contain a readable Orion4D workflow.")
    return json.loads(data)


def png(image, workflow=None):
    output = io.BytesIO()
    display_image(image).save(output, format="PNG", compress_level=3, **workflow_metadata(workflow))
    return output.getvalue()
