"""Exercise the public handler through a local socket with temporary media."""
from base64 import b64encode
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
from execution import Run, Runs
from graph_values import ImageComparison, Series
from preview_cache import BatchPreview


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

    def test_chat_requires_local_origin_and_json(self):
        body = json.dumps({"action": "poll", "session": "a" * 32}).encode()
        origin = f"http://127.0.0.1:{self.http.server_port}"
        self.post("/api/chat", body, 403, "application/json")
        self.post("/api/chat", body, 400, "application/json", Origin="https://example.org")
        self.post("/api/chat", body, 400, "text/plain", Origin=origin)
        self.post("/api/chat", b"x" * 4100, 400, "application/json", Origin=origin)
        _, response = self.post("/api/chat", body, 200, "application/json", Origin=origin)
        self.assertEqual(json.loads(response), {"state": "offline"})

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

    def workflow_request(self, suffix, payload, status=200):
        return self.post("/api/workflows" + suffix, json.dumps(payload).encode(), status, "application/json")[1]

    def test_workflow_library_and_conflict(self):
        with TemporaryDirectory() as tmp, patch.object(server, "WORKFLOWS", Path(tmp)):
            self.workflow_request("/manage", {"action": "create-folder", "name": "Examples"})
            graph = {"version": 1, "nodes": [{"id": "sample", "type": "source"}]}
            item = {"folder": "Examples", "name": "Test", "workflow": graph}
            saved = json.loads(self.workflow_request("", item))
            conflict = json.loads(self.workflow_request("", item, 409))
            self.assertEqual(conflict["version"], saved["version"])
            self.workflow_request("", {**item, "expected": saved["version"]})
            copy = {"action": "copy", "folder": "Examples", "name": "Test", "newName": "Copy"}
            self.workflow_request("/manage", copy)
            self.workflow_request("/manage", copy, 409)
            result = json.loads(self.get("/api/workflows?folder=Examples&name=Copy", 200)[1])
            self.assertEqual(result["workflow"]["nodes"][0]["id"], "sample")
            self.assertEqual(result["folder"], "Examples")
            self.assertIn("Examples", json.loads(self.get("/api/workflows", 200)[1])["folders"])
            self.get("/api/workflows?name=Missing", 404)

    def test_workflow_exports_and_protected_original(self):
        graph = {"version": 1, "nodes": [
            {"id": "a", "type": "unavailable", "params": {"key": "private"}},
            {"id": "b", "type": "offline", "inputs": {"image": "a"},
             "params": {"label": "example", "key": "private", "other": "private"}},
        ]}
        payload = {"name": "Original", "workflow": graph}
        with TemporaryDirectory() as tmp, patch.object(server, "WORKFLOWS", Path(tmp)), \
                patch.dict(server.CUSTOM_NODES.known_schemas, {"offline": {"label": False, "key": True}}):
            original = Path(tmp) / "Original.json"
            original.write_text(json.dumps(graph), encoding="utf-8")
            self.workflow_request("", payload, 400)
            self.workflow_request("", {**payload, "workflow": {"version": 1, "nodes": []}}, 400)
            self.assertEqual(json.loads(original.read_bytes()), graph)
            clean = json.loads(self.workflow_request("/export", payload))
            self.assertEqual(clean["nodes"][0]["params"], {})
            self.assertEqual(clean["nodes"][1]["params"], {"label": "example"})
            self.assertEqual(clean["nodes"][1]["inputs"], {"image": "a"})
            image = io.BytesIO()
            Image.new("RGB", (16, 16)).save(image, "PNG")
            png = self.workflow_request("/export-image", {**payload, "image": b64encode(image.getvalue()).decode()})
            restored = json.loads(self.post("/api/workflows/image", png, 200)[1])
            self.assertEqual(restored["workflow"], clean)

    def test_nested_workflow_seeds_and_private_fields(self):
        nested = {"version": 1, "nodes": [
            {"type": "seed", "id": "s", "params": {"seed": 1, "seed_mode": "randomize"}},
            {"type": "fixture", "id": "f", "params": {"token": "private", "label": "public"}},
        ]}
        graph = {"version": 1, "nodes": [{"type": "cluster", "id": "c", "graph": nested}]}
        with patch.dict(server.NODE_DESCRIPTIONS, {"fixture": {"fields": {"token": {"password": True}}}}):
            cleaned = server.public_workflow(graph, {"c/s": 42})
        seed, fixture = cleaned["nodes"][0]["graph"]["nodes"]
        self.assertEqual(seed["params"], {"seed": 42, "seed_mode": "fixed"})
        self.assertEqual(fixture["params"], {"label": "public"})
        self.assertEqual(nested["nodes"][0]["params"]["seed"], 1)

    def test_submit_batch_and_reorder_queue(self):
        runs = Runs()
        # Hold the worker slot so the pending queue can be inspected deterministically.
        runs.current = Run()
        graph = {"version": 1, "nodes": [
            {"type": "seed", "id": "seed1", "params": {"seed": 42, "seed_mode": "fixed"}}
        ]}
        payload = {"workflow": graph, "label": " Test ", "all": True}

        def submit(count, status=201):
            body = json.dumps({**payload, "count": count}).encode()
            return json.loads(self.post("/api/runs", body, status, "application/json")[1])

        with patch.object(server, "RUNS", runs):
            for count in (0, 65, True):
                submit(count, 400)
            self.assertEqual(len(runs.pending), 0)
            first = submit(1)
            self.assertEqual(first["label"], "Test")
            self.assertEqual(first["queuedSeeds"], {"seed1": 42})
            jobs = submit(2)["jobs"]
            self.assertEqual([job["label"] for job in jobs], ["Test (1/2)", "Test (2/2)"])
            self.assertEqual([job["number"] for job in jobs], [2, 3])
            self.assertTrue(all(job["queuedSeeds"] == {"seed1": 42} for job in jobs))
            last = jobs[-1]["id"]
            self.post(f"/api/queue/{last}/front", b"", 200)
            queue = json.loads(self.get("/api/queue", 200)[1])
            self.assertEqual(queue["pending"][0]["id"], last)
            self.post(f"/api/queue/{last}/cancel", b"", 200)
            self.assertEqual(json.loads(self.get(f"/api/runs/{last}", 200)[1])["state"], "cancelled")
            self.post(f"/api/queue/{last}/cancel", b"", 400)
            self.post("/api/queue/clear", b"", 200)
            self.assertFalse(runs.pending)
            self.post("/api/queue/clear-history", b"", 200)
            self.assertFalse(json.loads(self.get("/api/queue", 200)[1])["history"])

    def test_run_controls_and_scoped_results(self):
        runs = Runs()
        run = runs.current = Run()
        url = f"/api/runs/{run.id}"
        with patch.object(server, "RUNS", runs):
            self.assertEqual(json.loads(self.get("/api/runs/current", 200)[1])["id"], run.id)
            for action, state in (("pause", "pausing"), ("resume", "running")):
                self.assertEqual(json.loads(self.post(f"{url}/{action}", b"", 200)[1])["state"], state)
            with patch.object(server, "mcp_enabled", return_value=False):
                self.get(f"/api/mcp/runs/{run.id}", 403)
            with patch.object(server, "mcp_enabled", return_value=True):
                self.post(f"/api/mcp/runs/{run.id}/pause", b"", 404)
                self.assertEqual(run.state, "running")
            run.finish("completed", results={"group/out": server.result_payload(42, True)})
            self.assertEqual(json.loads(self.get(url, 200)[1])["targets"], ["group/out"])
            self.assertEqual(json.loads(self.get(url + "/result/group%2Fout", 200)[1]), {"value": 42})
            self.get(url + "/result/unknown", 404)
            self.get("/api/runs/" + "0" * 32, 404)

    def test_run_payload_previews_and_series(self):
        image = Image.new("RGB", (1200, 600), "orange")
        mime, data, headers = server.result_payload(BatchPreview(image, 3, "r1"), True)
        self.assertEqual(mime, "image/png")
        self.assertEqual(headers["X-Image-Size"], "1200 x 600")
        self.assertEqual(headers["X-Series-Length"], "3")
        self.assertEqual(headers["X-Preview-Revision"], "r1")
        with Image.open(io.BytesIO(data)) as preview:
            self.assertEqual(preview.size, (1000, 500))
        _, data, headers = server.result_payload(Series(105, lambda i: i), False)
        self.assertEqual(headers["X-Series-Length"], "105")
        self.assertEqual(json.loads(data), {"value": list(range(100)), "total": 105})
        mime, data, _ = server.result_payload(ImageComparison(image, image), True, comparison_files=True)
        self.assertTrue(mime.startswith("multipart/form-data; boundary="))
        self.assertEqual(data.count(b"Content-Type: image/png"), 2)

    def test_resolve_connected_editor_parameters(self):
        graph = {"version": 1, "nodes": [
            {"id": "p", "type": "primitive", "params": {"mode": "text", "text": "étoile"}},
            {"id": "t", "type": "text", "params": {"value": "local"}, "inputs": {"value": "p"}},
        ]}

        def resolve(fields, status=200):
            payload = {"workflow": graph, "target": "t", "fields": fields}
            body = self.post("/api/node-parameters/resolve", json.dumps(payload).encode(),
                             status, "application/json")[1]
            return json.loads(body)

        self.assertEqual(resolve(["value"]), {"value": "étoile"})
        for fields in ([], ["value", "value"], ["unknown"]):
            resolve(fields, 400)
        graph["nodes"][1]["inputs"].clear()
        self.assertEqual(resolve(["value"]), {"value": "local"})

    def test_editor_input_snapshot(self):
        key = "a" * 32
        target = {"id": "preview", "type": "sam31_interactive", "inputs": {}}
        graph = {"version": 1, "cacheId": key, "nodes": [
            {"id": "src", "type": "source", "params": {"asset": "demo"}}, target,
        ]}

        def resolve():
            payload = json.dumps({"workflow": graph, "target": "preview"}).encode()
            return json.loads(self.post("/api/node-editor-inputs/resolve", payload, 200, "application/json")[1])

        with TemporaryDirectory() as tmp, patch("node_extensions.PROJECT_ROOT", Path(tmp)):
            self.assertEqual(resolve(), {"inputs": {}, "images": {}, "ui": {}})
            target["inputs"]["image"] = "src"
            snapshot = resolve()
            self.assertTrue(snapshot["ui"]["editor_input_snapshot"])
            state = json.loads(self.get(f"/api/node-editors/{key}/preview/state", 200)[1])
            self.assertEqual(state["inputs"], snapshot["inputs"])
            info = snapshot["inputs"]["image"]
            with Image.open(io.BytesIO(self.get(info["url"], 200)[1])) as image:
                self.assertEqual(image.size, (info["width"], info["height"]))

    def test_reading_preview_input_preserves_cached_output(self):
        key = "d" * 32
        graph = {"version": 1, "cacheId": key, "nodes": [
            {"id": "src", "type": "source", "params": {"asset": "demo"}},
            {"id": "view", "type": "output", "inputs": {"image": "src"}},
        ]}
        payload = json.dumps({"workflow": graph, "target": "view"}).encode()
        with TemporaryDirectory() as tmp, patch("node_extensions.PROJECT_ROOT", Path(tmp)), \
                patch("preview_cache.ROOT", Path(tmp) / "previews"):
            server.preview_cache.save(key, "view", Image.new("RGB", (16, 8), "red"))
            url = f"/api/previews/{key}/view/image"
            original = self.get(url, 200)[1]
            response = self.post("/api/node-editor-inputs/resolve", payload, 200, "application/json")[1]
            self.assertIn("image", json.loads(response)["inputs"])
            self.assertEqual(self.get(url, 200)[1], original)

    def test_preview_paste_thumbnail_mask_and_clear(self):
        url = "/api/previews/" + "b" * 32 + "/cluster/picture"
        data = io.BytesIO()
        Image.new("RGBA", (1200, 600), (10, 20, 30, 78)).save(data, "PNG")
        with TemporaryDirectory() as tmp, patch("preview_cache.ROOT", Path(tmp)):
            self.get(url + "/image", 404)
            self.post(url + "/paste", data.getvalue(), 200)
            headers, raw = self.get(url + "/thumbnail", 200)
            self.assertEqual(headers["X-Image-Size"], "1200 x 600")
            with Image.open(io.BytesIO(raw)) as thumb:
                self.assertEqual(thumb.size, (1000, 500))
            with Image.open(io.BytesIO(self.get(url + "/mask", 200)[1])) as mask:
                self.assertEqual(mask.getpixel((0, 0)), 78)
            self.get(url + "/image?index=invalid", 400)
            self.post(url + "/clear", b"", 200)
            self.get(url + "/image", 404)

    def test_preview_batch_frames_and_revisions(self):
        key = "c" * 32
        url = f"/api/previews/{key}/frames"
        frames = [Image.new("RGB", (448, 224), color) for color in ("red", "blue")]
        with TemporaryDirectory() as tmp, patch("preview_cache.ROOT", Path(tmp)):
            batch = server.preview_cache.save_batch(key, "frames", frames, 2, None, lambda: None)
            headers, raw = self.get(url + "/tile?index=-1&revision=" + batch.revision, 200)
            self.assertEqual(headers["X-Series-Length"], "2")
            self.assertEqual(headers["X-Preview-Index"], "1")
            with Image.open(io.BytesIO(raw)) as tile:
                self.assertEqual(tile.size, (224, 112))
                self.assertEqual(tile.getpixel((0, 0)), (0, 0, 255))
            self.get(url + "/image?index=2", 404)
            self.get(url + "/image?revision=stale", 404)

    def test_model_directory_round_trip(self):
        from unittest.mock import Mock

        spec = Mock(settings_key="fixture_dir", extensions={".pth"})
        with (TemporaryDirectory() as tmp,
              patch.object(server, "SETTINGS", Path(tmp) / "data" / "settings.json"),
              patch.object(server, "MODELS", Path(tmp)),
              patch.object(server, "MODEL_FORMATS", {"fixture": spec}),
              patch.object(server, "model_directories", {"fixture": None})):
            folder = Path(tmp) / "custom"
            folder.mkdir()
            for name in ("b.PTH", "A.pth", "ignored.txt"):
                (folder / name).touch()

            def save(path, status=200):
                body = json.dumps({"kind": "fixture", "path": path}).encode()
                return json.loads(self.post("/api/models/directory", body, status, "application/json")[1])

            save("relative", 400)
            self.assertFalse(server.SETTINGS.exists())
            entry = save(str(folder))["models"]["fixture"]
            self.assertEqual(entry, {"directory": str(folder), "files": ["A.pth", "b.PTH"], "error": None})
            self.assertEqual(server.read_model_directories(), {"fixture": folder})
            self.assertEqual(server.model_path("fixture", "b.PTH"), (folder / "b.PTH").resolve())
            with self.assertRaises(ValueError):
                server.model_path("fixture", "../outside.pth")
            save(str(folder))
            spec.clear_cache.assert_called_once_with()
            with patch.object(server, "pick_directory", return_value=None) as picker:
                _, body = self.post("/api/models/pick", b'{"kind":"fixture"}', 200, "application/json")
                picker.assert_called_once_with(folder, "Choose Model Directory")
                self.assertIsNone(json.loads(body)["path"])
            self.assertEqual(save(None)["models"]["fixture"]["directory"], tmp)
            self.assertEqual(server.read_model_directories(), {"fixture": None})
            self.assertEqual(spec.clear_cache.call_count, 2)

    def test_shared_model_paths_and_download_guard(self):
        with (patch.object(server.model_paths, "status", return_value={"folders": []}),
              patch.object(server.model_paths, "save_settings", return_value={"saved": True}) as save,
              patch.object(server, "update_jobs_busy", return_value=False),
              patch.object(server.MODEL_DOWNLOADS, "has_pending", return_value=True) as pending):
            self.assertEqual(json.loads(self.get("/api/model-paths", 200)[1]), {"folders": []})
            _, body = self.post("/api/model-paths", b'{}', 400, "application/json")
            self.assertIn(b"pending model downloads", body)
            save.assert_not_called()
            pending.return_value = False
            _, body = self.post("/api/model-paths", b'{}', 200, "application/json")
            self.assertTrue(json.loads(body)["saved"])
            save.assert_called_once()

    def test_model_manager_http(self):
        with (patch.object(server.MODEL_DOWNLOADS, "status", return_value={"cursor": 8}) as status,
              patch.object(server.MODEL_DOWNLOADS, "workflow", return_value={"missing": []}) as check):
            _, body = self.get("/api/model-manager/status?since=7", 200)
            status.assert_called_once_with("7")
            self.assertEqual(json.loads(body)["cursor"], 8)
            self.get("/api/model-manager/unknown", 404)
            self.post("/api/model-manager/workflow", b'{}', 400)
            self.post("/api/model-manager/workflow", b'[]', 400, "application/json")
            self.post("/api/model-manager/workflow", b'{}', 200, "application/json")
            check.assert_called_once_with({})

    def test_editor_status_logs_and_resources(self):
        with (patch.object(server, "backend_status", return_value={"models": {}}),
              patch.object(server.log_history, "since", return_value={"cursor": 9}) as history,
              patch.object(server, "system_usage", return_value={"cpu": 25, "gpu": None})):
            status = json.loads(self.get("/api/status", 200)[1])
            self.assertEqual(status["editorProtocol"], 3)
            self.assertEqual(status["projectRoot"], str(server.ROOT))
            self.get("/api/logs?after=invalid", 400)
            self.get("/api/logs?after=1&after=2", 400)
            history.assert_not_called()
            self.assertEqual(json.loads(self.get("/api/logs?after=-3", 200)[1])["cursor"], 9)
            history.assert_called_once_with(0)
            usage = json.loads(self.get("/api/resources", 200)[1])
            self.assertEqual(usage, {"cpu": 25, "gpu": None})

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
