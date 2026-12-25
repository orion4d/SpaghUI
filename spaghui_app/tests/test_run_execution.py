"""Run queued workflows against temporary output, preview and staging directories."""
from collections import OrderedDict
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

import spaghui_app
import media_files
import preview_cache
import server
from execution import Run
from graph_values import Series
from nodes import Node


def node(key, kind, inputs=None, **params):
    return {"id": key, "type": kind, "inputs": inputs or {}, "params": params}


def graph(*nodes):
    return {"version": 1, "nodes": list(nodes)}


class RunExecutionTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.output = root / "outputs"
        self.tmp = root / "tmp"
        self.enterContext(patch.multiple(server, OUTPUTS=self.output, TMP=self.tmp,
                                         CACHE=OrderedDict(), CACHE_BYTES=0))
        self.enterContext(patch.object(preview_cache, "ROOT", root / "previews"))
        self.mcp = self.enterContext(patch.object(server, "mcp_enabled", return_value=False))
        self.copy = self.enterContext(patch("nodes.copy_to_clipboard.copy"))
        self.job = Run(3, label="Execution test")

    def execute(self, workflow, **options):
        server.execute_run(self.job, {"workflow": workflow, "all": True, **options})
        self.assertFalse(server.RUN_LOCK.locked())
        self.assertIsNone(media_files.ACTIVE.get())
        self.assertFalse(list(self.tmp.glob("run-*")))

    def batch(self, length, item):
        source = Node("Frames", "F", "Test", lambda params: Series(length, item), ports=())
        self.enterContext(patch.dict(server.CATALOG, fixture=source))
        return graph(node("input", "fixture"), node("view", "output", {"image": "input"}),
                     node("save", "save_image", {"image": "input"}, filename="frame", naming="increment"))

    def test_batch_previews_numbered_files_and_embedded_seed(self):
        data = self.batch(2, lambda i: Image.new("RGB", (4, 3), (10 + i, 0, 0)))
        data["nodes"].append(node("seed", "seed", seed=1))
        self.mcp.return_value = True
        self.execute(data, _queued_seeds={"seed": 77})
        self.assertEqual(self.job.state, "completed", self.job.error)
        self.assertEqual(self.job.batch, {"index": 2, "total": 2})
        self.assertEqual(self.job.progress_percent, 100)
        self.assertEqual(self.job.saved, ["frame_000001.png", "frame_000002.png"])
        self.assertEqual(self.job.preview_versions, {"view": 2})
        self.assertEqual(self.job.mcp_report.outputs, self.output)
        headers = self.job.results["view"][2]
        self.assertEqual(headers["X-Series-Length"], "2")
        for i, name in enumerate(self.job.saved):
            frame, _ = preview_cache.original(preview_cache.namespace(data), "view", i,
                                              headers["X-Preview-Revision"])
            with Image.open(self.output / name) as saved, Image.open(io.BytesIO(frame)) as preview:
                self.assertEqual(saved.getpixel((0, 0))[0], 10 + i)
                self.assertEqual(saved.convert("RGBA").tobytes(), preview.convert("RGBA").tobytes())
                self.assertEqual(json.loads(saved.info["workflow"])["nodes"][-1]["params"]["seed"], 77)
        self.assertEqual(data["nodes"][-1]["params"]["seed"], 1)

    def test_stop_keeps_finished_frame_and_discards_partial_output(self):
        def frame(i):
            if i == 1:
                self.job.command("stop")
                (Path(media_files.get_output_directory()) / "partial.txt").write_text("unfinished")
            return Image.new("RGB", (3, 2))

        self.execute(self.batch(3, frame))
        self.assertEqual(self.job.state, "stopped", self.job.error)
        self.assertEqual(self.job.saved, ["frame_000001.png"])
        self.assertEqual([p.name for p in self.output.iterdir()], self.job.saved)
        self.assertEqual(self.job.preview_versions, {"view": 1})

    def test_empty_batch_clears_previous_preview(self):
        data = self.batch(0, lambda i: self.fail("Empty sequence was read"))
        key = preview_cache.namespace(data)
        preview_cache.save(key, "view", Image.new("RGB", (3, 2)))
        self.execute(data)
        self.assertEqual(self.job.state, "completed", self.job.error)
        self.assertEqual(self.job.results["view"][2]["X-Series-Length"], "0")
        with self.assertRaises(FileNotFoundError):
            preview_cache.original(key, "view")
        self.assertFalse(self.job.saved)

    def test_single_target_never_publishes_files(self):
        self.execute(self.batch(1, lambda i: Image.new("RGB", (4, 3))), all=False, target="save")
        self.assertEqual(self.job.state, "completed", self.job.error)
        self.assertEqual(list(self.job.results), ["save"])
        self.assertFalse(self.job.saved)
        self.assertFalse(self.output.exists())

    def test_cluster_scope_and_display_before_other_targets(self):
        def inspect(params):
            self.assertEqual(json.loads(self.job.result("box/display")[1])["value"], "inside")
            return "next"

        target = Node("Monitor", "T", "Test", inspect, ports=(), run_target=True)
        inner = graph(node("monitor", "fixture"), node("word", "text", value="inside"),
                      node("display", "show_text", {"text": "word"}), node("empty", "save_image"),
                      {**node("muted", "show_text", {"text": "word"}), "mode": "mute"})
        data = graph({**node("box", "cluster"), "graph": inner}, node("other", "fixture"))
        with patch.dict(server.CATALOG, fixture=target):
            self.execute(data, scope="box")
        self.assertEqual(self.job.state, "completed", self.job.error)
        self.assertEqual(list(self.job.results), ["box/monitor", "box/display"])
        self.assertEqual(self.job.preview_versions, {"box/display": 1})
        self.assertIsNone(self.job.mcp_report)

    def test_invalid_scope_fails_before_evaluation(self):
        with patch.object(server, "evaluate") as evaluate:
            self.execute(graph(node("word", "text")), scope="word")
            evaluate.assert_not_called()
        self.assertEqual(self.job.state, "failed")
        self.assertIn("Target cluster not found", self.job.error)

    def test_clipboard_uses_last_value_after_begin_save(self):
        self.copy.side_effect = lambda value: self.assertEqual(self.job.state, "saving")
        source = Node("Text", "T", "Test", lambda p: Series(2, lambda i: str(i)),
                      ports=(), output_types={"out": "text"})
        with patch.dict(server.CATALOG, fixture=source):
            self.execute(graph(node("input", "fixture"), node("copy", "copy_to_clipboard", {"value": "input"})))
        self.assertEqual(self.job.state, "completed", self.job.error)
        self.copy.assert_called_once_with("1")
        self.assertTrue(self.job.copied)

    def test_publish_resolves_filename_collision(self):
        self.output.mkdir()
        original = self.output / "result.txt"
        original.write_text("original")

        def write(params):
            (Path(media_files.get_output_directory()) / original.name).write_text("new")
            return original.name

        source = Node("File", "T", "Test", write, ports=(), run_target=True)
        with patch.dict(server.CATALOG, fixture=source):
            self.execute(graph(node("file", "fixture")))
        self.assertEqual(self.job.state, "completed", self.job.error)
        name = json.loads(self.job.results["file"][1])["value"]
        self.assertEqual(self.job.saved, [name])
        self.assertEqual(original.read_text(), "original")
        self.assertEqual((self.output / name).read_text(), "new")

    def test_final_exports_and_timing_deduplication(self):
        def evaluate(workflow, targets, output, *, on_item, **kwargs):
            on_item({"word": "late.txt"}, 0, {"word": 1})
            (Path(media_files.get_output_directory()) / "late.txt").write_text("last")
            steps = [{"id": "word", "cached": hit, "ms": ms} for hit, ms in [(True, 0), (False, 5), (True, 0)]]
            return {}, steps

        with patch.object(server, "evaluate", evaluate), patch.object(
                self.job, "begin_save", wraps=self.job.begin_save) as begin:
            self.execute(graph(node("word", "text")), target="word")
        self.assertEqual(self.job.state, "completed", self.job.error)
        begin.assert_called_once_with()
        self.assertEqual(self.job.timings, [{"id": "word", "cached": False, "ms": 5}])
        self.assertEqual(self.job.saved, ["late.txt"])
        self.assertEqual((self.output / "late.txt").read_text(), "last")

    def test_failed_node_discards_staged_files(self):
        def fail(params):
            (Path(media_files.get_output_directory()) / "partial.txt").write_text("unfinished")
            raise ValueError("fixture interrupted")

        source = Node("File", "T", "Test", fail, ports=(), run_target=True)
        with patch.dict(server.CATALOG, fixture=source):
            self.execute(graph(node("file", "fixture")))
        self.assertEqual(self.job.state, "failed")
        self.assertIn("fixture interrupted", self.job.error)
        self.assertFalse(self.output.exists())
        self.copy.assert_not_called()
