"""Exercise the public handler through a local socket with temporary media."""
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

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
        client = HTTPConnection("127.0.0.1", self.http.server_port, timeout=5)
        try:
            client.request("GET", path, headers=headers)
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
