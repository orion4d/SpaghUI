"""ImageSR checks without network access, weights or a CUDA device."""
import json
from pathlib import Path
import unittest
from unittest.mock import Mock

import numpy as np
from PIL import Image

import spaghui_app
from nodes import kandinsky_imagesr as sr
from nodes.kandinsky_imagesr.tiles import assemble


class ImageSRTests(unittest.TestCase):
    def test_published_settings(self):
        config = json.loads(Path(sr.__file__).with_name("transformer_config.json").read_text())
        for factor, default in ((1, 0.05), (2, 0.15), (4, 0.244)):
            self.assertEqual(len(sr.TIMES[factor]), 9)
            self.assertEqual(sr.TIMES[factor][4], default)
            self.assertTrue(set(sr.TIMES[factor]) <= set(config["baked_timesteps"]))

    def test_overlap_and_progress(self):
        pixels = np.random.default_rng(42).integers(256, size=(128, 1203, 4), dtype=np.uint8)
        check = Mock()
        result = assemble(Image.fromarray(pixels), 1, lambda x: x, check)
        np.testing.assert_array_equal(np.asarray(result), pixels)
        self.assertEqual([call.args[0] for call in check.report.call_args_list], [0.5, 1])

    def test_padding_and_alpha(self):
        image = Image.new("RGBA", (29, 13), (87, 67, 143, 102))
        for factor in (2, 4):
            result = assemble(image, factor, lambda x: x, lambda: None)
            self.assertEqual(result.size, (29 * factor, 13 * factor))
            self.assertEqual(result.getextrema(), ((87, 87), (67, 67), (143, 143), (102, 102)))

    def test_abort_before_next_tile(self):
        check = Mock(side_effect=[None, InterruptedError()])
        predict = Mock(side_effect=lambda x: x)
        with self.assertRaises(InterruptedError):
            assemble(Image.new("RGB", (1025, 15)), 1, predict, check)
        predict.assert_called_once()

    def test_missing_model_and_size_limit(self):
        node = sr.NODES["kandinsky_imagesr"]
        self.assertEqual(node.port_types["model"], "diffusion_model")
        self.assertEqual(node.port_types["vae"], "vae")
        self.assertNotIn("model", node.fields)
        with self.assertRaisesRegex(ValueError, "diffusion model"):
            node.process({}, Image.new("RGB", (1, 1)), None, None, None, checkpoint=Mock())
        with self.assertRaisesRegex(ValueError, "MP"):
            node.process({"scale": "4"}, Image.new("L", (1601, 1600)), None, None, None, checkpoint=Mock())
