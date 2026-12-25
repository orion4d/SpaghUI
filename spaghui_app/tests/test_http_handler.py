"""Exercise the public handler through a local socket with temporary media."""
from http.client import HTTPConnection
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

from PIL import Image

import spaghui_app
import server


class HttpHandlerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "style.css").write_bytes(b"body {}")
        (root / "sample.wav").write_bytes(b"0123456789")
        node = patch.dict(server.NODE_WEB, {"fixture": root})
        node.start()
        cls.addClassCleanup(node.stop)

        class Handler(server.Handler):
            def do_GET(self):
                if self.path == "/test-audio":
                    self.serve_audio(root / "sample.wav")
                else:
                    super().do_GET()

        cls.http = server.SpaghUIServer(("127.0.0.1", 0), Handler)
        cls.addClassCleanup(cls.http.server_close)
        thread = threading.Thread(target=cls.http.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        cls.addClassCleanup(thread.join)
        cls.addClassCleanup(cls.http.shutdown)

    def get(self, path, status, **headers):
        return self.request("GET", path, status, None, headers)

    def post(self, path, body, status, content_type="application/octet-stream", **headers):
        return self.request("POST", path, status, body, {"Content-Type": content_type, **headers})

    def request(self, method, path, status, data, headers):
        client = HTTPConnection("127.0.0.1", self.http.server_port, timeout=5)
        try:
            client.request(method, path, body=data, headers=headers)
            response = client.getresponse()
            body = response.read()
            self.assertEqual(response.status, status)
            self.assertEqual(int(response.headers["Content-Length"]), len(body))
            self.assertEqual(response.headers["X-Content-Type-Options"], "nosniff")
            return response.headers, body
        finally:
            client.close()

    def test_editor_and_static_assets(self):
        headers, page = self.get("/", 200)
        self.assertIn(b'/app.js', page)
        self.assertEqual(headers["Cache-Control"], "no-store")
        headers, script = self.get("/app.js?v=test", 200)
        self.assertEqual(headers.get_content_type(), "text/javascript")
        self.assertTrue(script)
        headers, body = self.get("/unknown-resource", 404)
        self.assertEqual(headers.get_content_type(), "application/json")
        self.assertIn(b"Resource not found.", body)

    def test_node_assets(self):
        headers, body = self.get("/nodes/fixture/web/style.css", 200)
        self.assertEqual(headers.get_content_type(), "text/css")
        self.assertEqual(body, b"body {}")
        for file in ("missing.css", "sample.wav"):
            with self.subTest(file=file):
                self.get("/nodes/fixture/web/" + file, 404)

    def test_local_origin(self):
        self.get("/", 200, Origin=f"http://127.0.0.1:{self.http.server_port}")
        self.get("/", 403, Origin="https://example.invalid")

    def test_asset_upload_sample_and_mask(self):
        image = io.BytesIO()
        Image.new("RGBA", (16, 8), (24, 48, 96, 123)).save(image, "PNG")
        with TemporaryDirectory() as tmp, patch("nodes.source.ASSETS", Path(tmp)):
            _, body = self.post("/api/assets", image.getvalue(), 201)
            result = json.loads(body)
            self.assertEqual((result["width"], result["height"]), (16, 8))
            url = "/api/assets/" + result["asset"]
            _, sample = self.get(url + "/sample?x=0.25&y=0.5", 200)
            self.assertEqual(json.loads(sample)["rgb"], [24, 48, 96])
            self.get(url + "/sample?x=1&y=0", 400)
            for variant in ("mask", "preview", "image"):
                headers, raw = self.get(url + "/" + variant, 200)
                self.assertEqual(headers.get_content_type(), "image/png")
                with Image.open(io.BytesIO(raw)) as output:
                    self.assertEqual(output.size, (16, 8))
                    if variant == "mask":
                        self.assertEqual(output.getpixel((0, 0)), 123)
        self.get(url + "/image", 404)
        self.post("/api/assets", b"{}", 400, "application/json")

    def test_file_and_audio_upload(self):
        with TemporaryDirectory() as tmp, patch("media_files.UPLOADS", Path(tmp)):
            for path, name in (("/api/files", "example.dat"), ("/api/audio", "test.wav")):
                _, body = self.post(path, b"example", 201, **{"X-File-Name": name})
                stored = Path(tmp) / json.loads(body)["key"]
                self.assertEqual(stored.read_bytes(), b"example")
                self.assertEqual(stored.suffix, Path(name).suffix)
            self.post("/api/audio", b"example", 400, **{"X-File-Name": "test.txt"})

    def test_checkpoint_listing_and_cancel(self):
        with TemporaryDirectory() as tmp, patch("server.pick_directory", return_value=None) as dialog:
            path = Path(tmp) / "pick.safetensors"
            path.touch()
            (path.parent / "skip.txt").touch()
            data = json.dumps({"kind": "vae", "path": str(path)}).encode()
            _, body = self.post("/api/checkpoints", data, 200, "application/json")
            self.assertEqual(json.loads(body), {"directory": tmp, "files": [path.name],
                                                "projectDefault": False, "selected": path.name})
            _, body = self.post("/api/checkpoints/pick", data, 200, "application/json")
            self.assertIsNone(json.loads(body)["path"])
            dialog.assert_called_once_with(path.parent, "Choose VAE", "checkpoint")
            self.post("/api/checkpoints", b"{}", 400, "application/json")
            self.post("/api/depth-weights", b"{}", 400, "application/json")

    def test_audio_range(self):
        headers, body = self.get("/test-audio", 200)
        self.assertEqual(body, b"0123456789")
        self.assertEqual(headers["Accept-Ranges"], "bytes")
        self.assertEqual(headers["Cache-Control"], "private, max-age=3600")
        for request, bounds, expected in (("2-4", "2-4", b"234"), ("8-", "8-9", b"89"),
                                           ("-3", "7-9", b"789"), ("8-14", "8-9", b"89")):
            with self.subTest(request=request):
                headers, body = self.get("/test-audio", 206, Range="bytes=" + request)
                self.assertEqual(headers["Content-Range"], f"bytes {bounds}/10")
                self.assertEqual(body, expected)
        headers, body = self.get("/test-audio", 416, Range="bytes=10-")
        self.assertEqual(headers["Content-Range"], "bytes */10")
        self.assertEqual(body, b"")
