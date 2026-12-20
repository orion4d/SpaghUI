"""Exercise the native upscaler without downloading model weights."""
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

import spaghui_app
from graph_values import UpscaleModel, json_value, kind_of
from nodes.pytorch import NODES, run
from nodes.pytorch.tiled import assemble, spans


class UpscaleTests(unittest.TestCase):
    def setUp(self):
        self.rgb = Image.fromarray(np.random.default_rng(42).integers(
            0, 256, (93, 181, 3), dtype=np.uint8))

    def test_ports_and_legacy_workflows(self):
        self.assertIn("pytorch", NODES)
        loader = NODES["load_upscale_model"]
        ref = UpscaleModel(Path("folder/test.pth"), (1, 2, 3))
        self.assertEqual(kind_of(ref), "upscale_model")
        self.assertEqual(json_value(ref), "Upscale model · test.pth")
        self.assertFalse(loader.ports)
        self.assertEqual(loader.output_types["out"], "upscale_model")
        for key in ("upscale_image", "tiled_image_upscale"):
            self.assertEqual(NODES[key].port_types["upscale_model"], "upscale_model")
        with self.assertRaisesRegex(ValueError, "Load Upscale Model"):
            run("not a model", self.rgb, checkpoint=lambda: None)

    def test_exact_assembly_odd_dimensions(self):
        for overlap, feather in [(0, 0), (16, 0), (32, 7), (15, 4096)]:
            out, count = assemble(self.rgb, self.rgb.size, 64, overlap, feather, "lanczos",
                                  lambda patch: patch, lambda: None)
            self.assertGreater(count, 1)
            self.assertEqual(out.tobytes(), self.rgb.tobytes())

    def test_crossfade_in_output_pixels(self):
        colors = iter((0, 255))
        out, _ = assemble(self.rgb.crop((0, 0, 112, 16)), (224, 32), 64, 16, 8, "nearest-exact",
                          lambda part: Image.new("RGB", part.size, (next(colors), 0, 0)), lambda: None)
        line = np.asarray(out)[0, :, 0].astype(int)
        self.assertEqual(np.count_nonzero((line > 0) & (line < 255)), 8)
        self.assertTrue(np.all(np.diff(line) >= 0))

    def test_small_and_fractional_sizes(self):
        self.assertEqual(list(spans(1, 5, 64, 32)), [(0, 1, 0, 5)])
        for method in ("nearest-exact", "bilinear", "area", "bicubic", "lanczos"):
            out, _ = assemble(self.rgb, (317, 163), 64, 13, 0, method,
                              lambda patch: Image.new("RGB", patch.size, "white"), lambda: None)
            self.assertEqual(out.size, (317, 163))
            self.assertEqual(out.getextrema(), ((255, 255),) * 3)

    def test_retry_alpha_and_release(self):
        import torch
        ref = UpscaleModel(Path("test.pth"), (1, 2, 3))
        self.rgb.putalpha(123)
        def predict(torch, model, device, part):
            if part.width > 64:
                raise torch.cuda.OutOfMemoryError()
            return part
        with patch("nodes.pytorch.tiled.load_model", return_value=(torch, None, torch.device("cpu"), True)), \
                patch("nodes.pytorch.tiled.read_model") as load, \
                patch("nodes.pytorch.tiled.infer", side_effect=predict), patch("torch.cuda.empty_cache"):
            out = run(ref, self.rgb, 2, 128, 16, 0, "lanczos", True, checkpoint=lambda: None)
            self.assertEqual(out.size, (362, 186))
            self.assertEqual(out.getchannel("A").getextrema(), (123, 123))
            load.cache_clear.assert_called_once()

    def test_invalid_overlap_and_early_cancel(self):
        ref = UpscaleModel(Path("test.pth"), (1, 2, 3))
        with self.assertRaisesRegex(ValueError, "Overlap"):
            run(ref, self.rgb, 2, 64, 33, checkpoint=lambda: None)
        def cancel():
            raise InterruptedError

        with self.assertRaises(InterruptedError):
            assemble(self.rgb, self.rgb.size, 64, 16, 0, "area", self.fail, cancel)
