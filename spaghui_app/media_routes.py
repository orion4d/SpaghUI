"""Serve imported images, sample pixels and accept local media uploads."""
import re
from pathlib import Path
from urllib.parse import parse_qs, unquote

from PIL import Image

import imaging
from color_models import alpha_channel, display_image
from media_files import MAX_UPLOAD, save_upload, save_upload_stream
from nodes.source import DEMO, load_asset, store_asset
from sound_values import AUDIO_EXTENSIONS
from spaghui_app.media_picker import MAX_AUDIO_UPLOAD, MAX_IMAGE_UPLOAD, pick_media


def handle_get(handler, path, query_string):
    if path == "/demo.png":
        handler.reply(200, "image/png", imaging.png(DEMO))
        return True
    if path.startswith("/api/assets/") and path.endswith("/sample"):
        asset = path[len("/api/assets/"):-len("/sample")]
        try:
            query = parse_qs(query_string, max_num_fields=2)
            x, y = (float(query.get(key, ["nan"])[0]) for key in ("x", "y"))
            if not (0 <= x < 1 and 0 <= y < 1):
                raise ValueError("Invalid sample coordinates.")
        except ValueError as exc:
            handler.json(400, {"error": str(exc)})
            return True
        try:
            image = load_asset(asset)
            left, top = int(x * image.width), int(y * image.height)
            pixel = image.crop((left, top, left + 1, top + 1))
            rgb = display_image(pixel).convert("RGB").getpixel((0, 0))
            handler.json(200, {"rgb": rgb})
        except (ValueError, OSError, Image.DecompressionBombError):
            handler.json(404, {"error": "Local image not found."})
        return True
    asset_route = re.fullmatch(r"/api/assets/(demo|[a-f0-9]{64})/(preview|image|mask)", path)
    if asset_route:
        asset, variant = asset_route.groups()
        try:
            source = DEMO if asset == "demo" else load_asset(asset)
            if variant == "mask":
                image = alpha_channel(source) or Image.new("L", source.size, 255)
            else:
                image = display_image(source)
            if variant == "preview":
                image.thumbnail((480, 320), Image.Resampling.LANCZOS)
            handler.reply(200, "image/png", imaging.png(image), cache="private, max-age=31536000, immutable")
        except (ValueError, OSError, Image.DecompressionBombError):
            handler.json(404, {"error": "Local image not found."})
        return True
    return False


def handle_post(handler, path, length):
    if path == "/api/assets":
        if handler.headers.get_content_type() != "application/octet-stream":
            raise ValueError("Invalid image upload format.")
        if not 0 < length <= MAX_IMAGE_UPLOAD:
            raise ValueError("Image uploads are limited to 160 MiB.")
        handler.json(201, store_asset(handler.rfile.read(length)))
        return True
    pickers = {"/api/assets/pick": "image", "/api/audio/pick": "audio", "/api/video/pick": "video"}
    if path in pickers:
        result = pick_media(pickers[path], handler.headers.get("X-Video-Extensions"))
        handler.json(201 if result else 200, result)
        return True
    clipboard = re.fullmatch(r"/api/assets/(demo|[a-f0-9]{64})/clipboard", path)
    if clipboard:
        from nodes.copy_to_clipboard import copy

        asset = clipboard[1]
        copy(DEMO if asset == "demo" else load_asset(asset))
        handler.json(200, {"copied": True})
        return True
    if path == "/api/files":
        if handler.headers.get_content_type() != "application/octet-stream" or not 0 < length <= MAX_UPLOAD:
            raise ValueError("File size is limited to 32 MB.")
        name = unquote(handler.headers.get("X-File-Name", ""))[:240]
        handler.json(201, {"key": save_upload(handler.rfile.read(length), name)})
        return True
    if path == "/api/audio":
        if handler.headers.get_content_type() != "application/octet-stream" or not 0 < length <= MAX_AUDIO_UPLOAD:
            raise ValueError("Audio uploads are limited to 256 MB.")
        name = unquote(handler.headers.get("X-File-Name", ""))[:240]
        if Path(name).suffix.lower() not in AUDIO_EXTENSIONS:
            raise ValueError("Choose a WAV, FLAC, MP3, Ogg, AAC, AIFF, or ALAC audio file.")
        handler.json(201, {"key": save_upload_stream(handler.rfile, length, name)})
        return True
    return False
