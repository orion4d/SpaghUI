"""Pixel Shift regression tests using tiny deterministic CPU models."""
import unittest
from unittest.mock import Mock, patch

import torch
from PIL import Image

import spaghui_app
from graph_values import UpscaleModel
from nodes.pytorch import NODES
from nodes.pytorch.pixel_shift import PixelShift, offsets, translate


class Repeat:
    dtype = torch.float32
    scale = 2

    def __call__(self, x):
        return x.repeat_interleave(2, 2).repeat_interleave(2, 3)


class PixelShiftTests(unittest.TestCase):
    def test_seed_and_flip_plan(self):
        def plan(seed):
            return list(offsets(8, seed, 0.5, True, "bicubic"))
        self.assertEqual(plan(1), plan(1))
        self.assertNotEqual(plan(1), plan(2))
        self.assertEqual(plan(1)[0], (0, 0, ()))
        self.assertEqual(len({axes for _, _, axes in plan(1)[:4]}), 4)

    def test_subpixel_and_inverse_alignment(self):
        ramp = torch.arange(20).float().view(1, 1, 1, 20).expand(1, 3, 10, 20) / 20
        shifted = translate(ramp, 0.5, 0, "bilinear")
        torch.testing.assert_close(shifted[..., 2:], ramp[..., 2:] - 0.025)
        plan = ((1, -1, (-2, -1)), (-1, 1, (-1,)))
        result = PixelShift(plan, "nearest", "mean", 0.5, 0).apply(
            ramp, Repeat(), lambda: None, lambda x: None)
        torch.testing.assert_close(result[..., 2:-2, 2:-2], Repeat()(ramp)[..., 2:-2, 2:-2])

    def test_fusion_modes_and_even_median(self):
        for mode, expected in (("mean", 0.4), ("median", 0.3), ("mix", 0.375)):
            model = Mock(dtype=torch.float32, scale=1)
            model.side_effect = [torch.full((1, 3, 3, 3), x) for x in (0., 0.2, 1., 0.4)]
            shift = PixelShift(((0, 0, ()),) * 4, "nearest", mode, 0.25, 0)
            out = shift.apply(torch.zeros(1, 3, 3, 3), model, lambda: None, lambda x: None)
            torch.testing.assert_close(out, torch.full_like(out, expected))

    def test_node_tiles_alpha_and_progress(self):
        node = NODES["pixel_shift_upscale"]
        image = Image.new("RGBA", (81, 69), (128, 77, 42, 137))
        args = [UpscaleModel(None, ()), image] + [None] * (len(node.ports) - 2)
        progress = []
        checkpoint = Mock()
        checkpoint.report = progress.append
        with patch("nodes.pytorch.tiled.load_model", return_value=(torch, Repeat(), torch.device("cpu"), True)):
            result = node.process({"tile_size": 64, "overlap": 16, "passes": 3},
                                  *args, checkpoint=checkpoint)["out"]
        self.assertEqual(result.size, (162, 138))
        self.assertEqual(result.getextrema(), ((128, 128), (77, 77), (42, 42), (137, 137)))
        self.assertEqual(len(progress), 12)
        self.assertEqual(progress, sorted(progress))
        self.assertEqual(progress[-1], 1)

    def test_cancel_between_passes(self):
        shift = PixelShift(((0, 0, ()),) * 3, "nearest", "mean", 0, 0)
        checkpoint = Mock(side_effect=[None, InterruptedError()])
        progress = Mock()
        with self.assertRaises(InterruptedError):
            shift.apply(torch.ones(1, 3, 1, 1), Repeat(), checkpoint, progress)
        progress.assert_called_once_with(1 / 3)
