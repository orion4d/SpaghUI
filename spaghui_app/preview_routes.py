"""HTTP access to cached images, masks, batch frames and pasted previews."""
import io
from urllib.parse import parse_qs

from PIL import Image

from color_models import alpha_channel
import imaging
import preview_cache
from spaghui_app.media_picker import MAX_IMAGE_UPLOAD
from spaghui_app.run_results import result_payload


def handle_get(handler, path, query_string):
    cached = preview_cache.ROUTE.fullmatch(path)
    if cached and cached[3] in {"image", "thumbnail", "tile", "mask", "mask-thumbnail"}:
        try:
            variant = cached[3]
            if variant.startswith("mask"):
                image, mask = preview_cache.load(cached[1], cached[2])
                if mask is None:
                    mask = alpha_channel(image) or Image.new("L", image.size, 255)
                _, body, headers = result_payload(mask, variant.endswith("thumbnail"))
            else:
                query = parse_qs(query_string, max_num_fields=2)
                index = int(query.get("index", ["0"])[0])
                revision = query.get("revision", [None])[0]
                body, headers = preview_cache.original(cached[1], cached[2], index, revision, tile=variant == "tile")
                if variant != "tile":
                    with Image.open(io.BytesIO(body), formats=("PNG",)) as image:
                        if variant == "thumbnail":
                            _, body, dimensions = result_payload(image, True)
                        else:
                            dimensions = {"X-Image-Size": f"{image.width} x {image.height}"}
                    headers.update(dimensions)
            handler.reply(200, "image/png", body, headers)
        except ValueError:
            handler.json(400, {"error": "Invalid preview frame."})
        except (OSError, Image.DecompressionBombError):
            handler.json(404, {"error": "This preview is unavailable. Run the workflow to refresh it."})
        return True
    return False


def handle_post(handler, path, length):
    cached = preview_cache.ROUTE.fullmatch(path)
    if cached and cached[3] == "clear":
        preview_cache.clear(cached[1], cached[2])
        handler.json(200, {"cleared": True})
        return True
    if cached and cached[3] == "paste":
        if handler.headers.get_content_type() != "application/octet-stream" or not 0 < length <= MAX_IMAGE_UPLOAD:
            raise ValueError("Image uploads are limited to 160 MiB.")
        preview_cache.save(cached[1], cached[2], imaging.decode(handler.rfile.read(length)))
        handler.json(200, {"stored": True})
        return True
    return False
