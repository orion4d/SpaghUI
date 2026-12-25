"""Construct both networks without weights, GPU allocation or downloads."""
import unittest

import torch

import spaghui_app
from nodes.birefnet.vendor import full, lite


class BiRefNetTests(unittest.TestCase):
    def test_independent_backbones(self):
        with torch.device("meta"):
            models = [full.BiRefNet(), lite.BiRefNet()]
        for model, backbone, channels in zip(models, ("swin_v1_l", "swin_v1_t"), (192, 96)):
            with self.subTest(backbone=backbone):
                self.assertEqual(model.config.bb, backbone)
                self.assertEqual(model.decoder.config.bb, backbone)
                state = model.state_dict()
                self.assertEqual(tuple(state["bb.patch_embed.proj.weight"].shape), (channels, 3, 4, 4))
                self.assertIn("decoder.conv_out1.0.weight", state)
