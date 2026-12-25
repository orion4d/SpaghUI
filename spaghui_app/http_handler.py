"""Common HTTP responses, local origin checks and audio streaming for SpaghUI."""
import json
import os
import re
from http.server import BaseHTTPRequestHandler
from urllib.parse import urlsplit

from studio_log import log


class HTTPHandler(BaseHTTPRequestHandler):
    def log_request(self, code="-", size="-"):
        path = urlsplit(self.path).path
        if isinstance(code, int) and code >= 400 and not (code == 404 and path.startswith("/api/previews/")):
            log.warning("HTTP %s %s · %d", self.command, path, code)

    def log_error(self, message, *args):
        log.warning("HTTP · " + message, *args)

    def reply(self, status, content_type, body, headers=None, *, cache="no-store"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        try:
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            # The browser can close a pending request during reload or restart.
            self.close_connection = True

    def json(self, status, payload):
        self.reply(status, "application/json; charset=utf-8", json.dumps(payload).encode())

    def serve_audio(self, path):
        with path.open("rb") as audio:
            total = os.fstat(audio.fileno()).st_size
            start, end = 0, total - 1
            range_header = self.headers.get("Range")
            if range_header:
                match = re.fullmatch(r"bytes=([0-9]{0,16})-([0-9]{0,16})", range_header)
                if match and (match[1] or match[2]):
                    if match[1]:
                        start = int(match[1])
                        if match[2]:
                            end = min(end, int(match[2]))
                    else:
                        start = max(0, total - int(match[2]))
                if not match or not (match[1] or match[2]) or not 0 <= start <= end < total:
                    self.reply(416, "audio/wav", b"", {"Content-Range": f"bytes */{total}"})
                    return
            self.send_response(206 if range_header else 200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Cache-Control", "private, max-age=3600")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Accept-Ranges", "bytes")
            if range_header:
                self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
            self.end_headers()
            audio.seek(start)
            try:
                remaining = end - start + 1
                while remaining and (chunk := audio.read(min(remaining, 256 * 1024))):
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

    def check_host(self):
        host = self.headers.get("Host")
        expected = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
        if host not in expected:
            raise ValueError("Use the local address shown when the server starts.")
        origin = self.headers.get("Origin")
        if origin and origin != f"http://{host}":
            raise ValueError("External request rejected.")
