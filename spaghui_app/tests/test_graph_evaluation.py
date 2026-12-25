"""Exercise the evaluator via server.evaluate without loading model weights."""
from collections import OrderedDict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import spaghui_app
import server
from color_models import CMYK_ALPHA
from execution import RunStopped
from graph_values import InactiveOutput, Lut3D, Series
from nodes import ModelFiles, Node
from sound_values import Audio


def node(key, node_type, inputs=None, **params):
    return {"id": key, "type": node_type, "inputs": inputs or {}, "params": params}


def graph(*items):
    return {"version": 1, "nodes": list(items)}


def fixture(process, ports=(), **options):
    return Node("Fixture", "F", "Test", process, ports=ports, **options)


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.multiple(server, CACHE=OrderedDict(), CACHE_BYTES=0))

    def test_lru_budget_and_read_only_probes(self):
        def read(word, **options):
            data = graph(node("word", "text", value=word))
            return server.evaluate(data, "word", **options)[1][0]["cached"]

        with patch.object(server, "CACHE_LIMIT", 8):
            self.assertFalse(read("a"))
            self.assertFalse(read("b"))
            self.assertTrue(read("a"))
            self.assertFalse(read("oversized"))
            self.assertEqual(server.CACHE_BYTES, 8)
            self.assertTrue(read("b", controls_only=True))
            self.assertTrue(read("b", preview_only=True))
            self.assertFalse(read("c"))
            self.assertTrue(read("a"))
            self.assertFalse(read("b"))
            self.assertEqual(server.CACHE_BYTES, 8)

    def test_output_sizes_and_read_only_misses(self):
        image = Image.new("CMYK", (2, 3))
        image.info[CMYK_ALPHA] = Image.new("L", image.size)
        audio = Audio(np.zeros((1, 16), dtype=np.float32), 8000)
        lut = Lut3D(np.zeros((2, 2, 2, 3), dtype=np.float32))
        outputs = {"out": image, "sound": audio, "lut": lut, "value": 7, "name": "abc"}
        source = fixture(lambda params: outputs, control_provider=True, preview_provider=True)
        data = graph(node("source", "fixture"))
        with patch.dict(server.CATALOG, fixture=source):
            for mode in ("controls_only", "preview_only"):
                server.evaluate(data, "source", **{mode: True})
                self.assertEqual(server.CACHE_BYTES, 0)
                self.assertFalse(server.CACHE)
            server.evaluate(data, "source")
            self.assertEqual(server.CACHE_BYTES, 30 + 64 + 96 + 512 + 12)

    def test_model_fingerprint_and_execution_number(self):
        def process(params, model, execution_number):
            return model[1][-1], execution_number

        spec = ModelFiles("Test", "Engine", (".pth",), "test_dir", lambda: None)
        source = fixture(process, models=spec, uses_execution_number=True)
        data = graph(node("loader", "fixture", engine="sample.pth"))
        with TemporaryDirectory() as tmp, patch.dict(server.CATALOG, fixture=source):
            path = Path(tmp) / "sample.pth"
            with patch.object(server, "model_path", return_value=path):
                for size, number, hit in [(1, 1, False), (1, 1, True), (2, 1, False), (2, 2, False)]:
                    if not path.exists() or path.stat().st_size != size:
                        path.write_bytes(b"x" * size)
                    result, steps = server.evaluate(data, "loader", execution_number=number)
                    self.assertEqual(result, (size, number))
                    self.assertEqual(steps[0]["cached"], hit)

    def test_scoped_parameter_and_signature(self):
        reader = fixture(lambda params, read_parameter: read_parameter("local", "seed"),
                         reads_parameters=True, output_types={"out": "number"})
        local = node("local", "seed", seed=3)
        inner = graph(local, node("other", "seed"), node("read", "fixture"),
                      node("result", "cluster_output", {"value": "read"}, kind="number"))
        data = graph(node("local", "seed", seed=100), {**node("box", "cluster"), "graph": inner})
        with patch.dict(server.CATALOG, fixture=reader):
            for seed in (3, 5):
                local["params"]["seed"] = seed
                self.assertEqual(server.evaluate(data, "box", "result")[0], seed)
            local["inputs"]["seed"] = "other"
            with self.assertRaisesRegex(ValueError, "already connected"):
                server.evaluate(data, "box", "result")

    def test_queued_and_incremented_seeds_leave_graph_unchanged(self):
        data = graph(node("start", "seed", seed=5), node("rng", "random_number", seed=8, seed_mode="increment"))
        updates = {}
        self.assertEqual(server.evaluate(data, "start", queued_seeds={"start": 7}, seed_updates=updates)[0], 7)
        self.assertEqual(server.evaluate(data, "rng", "out_seed", seed_updates=updates)[0], 9)
        self.assertEqual(updates, {"start": 7, "rng": 9})
        self.assertEqual([item["params"]["seed"] for item in data["nodes"]], [5, 8])

    def test_bypass_mute_and_optional_input(self):
        muted = {**node("silent", "text", value="hidden"), "mode": "mute"}
        passthrough = {**node("b", "text", {"value": "first"}), "mode": "bypass"}
        data = graph(muted, node("first", "text", value="word"), passthrough,
                     node("fallback", "text", {"value": "silent"}, value="default"))
        with self.assertRaises(InactiveOutput):
            server.evaluate(data, "silent")
        values, steps = server.evaluate(data, ["b", "silent", "fallback"], multiple=True, skip_inactive=True)
        self.assertEqual(values, {"b": "word", "fallback": "default"})
        self.assertEqual([step["id"] for step in steps], ["first", "fallback"])

    def test_required_input_errors(self):
        dest = fixture(lambda params, image: image, (("image", "Image"),))
        with patch.dict(server.CATALOG, fixture=dest):
            for ref, message in [(None, "Connect the Image input"), ("text", "Incompatible port types"),
                                 ({"node": "text", "port": "missing"}, "Output port not found")]:
                data = graph(node("text", "text"), node("target", "fixture", {"image": ref}))
                with self.subTest(ref=ref), self.assertRaisesRegex(ValueError, message):
                    server.evaluate(data, "target")

    def test_lazy_series_and_batch_callbacks(self):
        calls = []
        source = fixture(lambda params: Series(3, lambda i: i))
        dest = fixture(lambda params, x: calls.append(x) or x + 1, (("image", "Image"),))
        data = graph(node("src", "source_fixture"), node("dest", "dest_fixture", {"image": "src"}))
        batches, items = [], []
        with patch.dict(server.CATALOG, source_fixture=source, dest_fixture=dest):
            seq, _ = server.evaluate(data, "dest")
            self.assertFalse(calls)
            self.assertEqual((seq.item(1), seq.item(1)), (2, 2))
            self.assertEqual(calls, [1])
            values, _ = server.evaluate(
                data, ["dest"], multiple=True, on_batch=lambda i, n: batches.append((i, n)),
                on_item=lambda row, i, lengths: items.append((i, row["dest"], lengths["dest"])))
        self.assertEqual(batches, [(0, 3), (1, 3), (2, 3)])
        self.assertEqual(items, [(0, 1, 3), (1, 2, 3), (2, 3, 3)])
        self.assertEqual(values, {"dest": 3})
        self.assertFalse(server.CACHE)

    def test_cancel_during_processing_does_not_cache(self):
        def process(params, checkpoint):
            checkpoint.report(0.5)
            checkpoint()
            return 42

        progress = []

        def stop(node_id=None):
            if progress and progress[-1] == 0.5:
                raise RunStopped()

        source = fixture(process, uses_checkpoint=True)
        with patch.dict(server.CATALOG, fixture=source), self.assertRaises(RunStopped):
            server.evaluate(graph(node("a", "fixture")), "a", checkpoint=stop,
                            on_progress=lambda key, name, fraction: progress.append(fraction))
        self.assertEqual(progress[-1], 0.5)
        self.assertFalse(server.CACHE)
