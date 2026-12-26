"""Exercise post-processing and video sequencing without CUDA or model files."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
from safetensors.numpy import save_file
import torch

import spaghui_app
from graph_values import Series
from nodes.birefnet import runtime as biref
from nodes.depth_anything import images, maps, temporal, video
from nodes import kandinsky_imagesr as sr
from diffusion.values import QwenCheckpoint


class DepthTests(unittest.TestCase):
    def test_near_mask_independent_of_depth_inversion_and_input_alpha(self):
        source = Image.new("RGBA", (3, 1), (10, 20, 30, 128))
        for family, prediction in (("Depth Anything V2", Image.fromarray(np.array([[0, 85, 255]], np.uint8))),
                                   ("Depth Anything 3", np.array([[4., 2., 1.]], np.float32))):
            def estimate(invert):
                return images.estimate(family, source, "", 252, "cpu", "long", "original", "inverse",
                                       0, 100, 1, 0, invert, "range", 60, 100, 0, False, check=Mock())

            with self.subTest(family=family), patch.object(images, "weights"), \
                    patch.object(images, "_prediction", return_value=prediction):
                depth, mask, out, w, h = estimate(False)
                other, same, _, _, _ = estimate(True)
                self.assertEqual((w, h), source.size)
                self.assertEqual(mask.tobytes(), bytes([0, 0, 255]))
                self.assertEqual(same.tobytes(), mask.tobytes())
                self.assertEqual(out.getchannel("A").tobytes(), bytes([0, 0, 128]))
                self.assertEqual(other.getpixel((0, 0))[0] + depth.getpixel((0, 0))[0], 255)

    def test_invalid_depth_and_device_selection(self):
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            images._normalize(np.array([[0., np.nan]]))
        with self.assertRaisesRegex(ValueError, "Mask min"):
            maps.mask_lut(50, 50, 0, False)
        with patch.object(torch.cuda, "is_available", return_value=True), \
                patch.object(torch.cuda, "mem_get_info", return_value=(3 * 2**30, 8 * 2**30)):
            self.assertEqual(maps.compute_device("auto"), "cuda")
            self.assertEqual(maps.compute_device("auto", video=True), "cpu")

    def video(self, frames, predict):
        with tempfile.TemporaryDirectory() as tmp, patch.object(video, "PROJECT_ROOT", Path(tmp)), \
                patch.object(video, "resolve"), patch.object(temporal, "predict", predict):
            return video.estimate(Series(len(frames), frames.__getitem__), "", "", 25, "", 252,
                                  "cpu", False, 50, 100, 0, False, check=Mock())

    def test_video_uses_one_scale_and_preserves_rate_and_order(self):
        def predict(frames, *args):
            for i, frame in enumerate(frames):
                yield np.full((2, 3), i, np.float32)

        depths, masks, fps, count = self.video([Image.new("RGB", (6, 4))] * 3, predict)
        self.assertEqual((fps, count), (25, 3))
        self.assertEqual(depths.item(2).size, (6, 4))
        self.assertEqual([frame.getpixel((0, 0))[0] for frame in depths], [0, 128, 255])
        self.assertEqual([frame.getpixel((0, 0)) for frame in masks], [0, 255, 255])

    def test_video_rejects_lost_frames_and_mixed_sizes(self):
        def predict(frames, *args):
            list(frames)
            yield np.zeros((2, 3), np.float32)

        frame = Image.new("RGB", (6, 4))
        with self.assertRaisesRegex(ValueError, "returned 1"):
            self.video([frame, frame], predict)
        with self.assertRaisesRegex(ValueError, "same size"):
            self.video([frame, Image.new("RGB", (4, 4))], predict)


class ModelTests(unittest.TestCase):
    def test_birefnet_variants_detected_by_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "renamed.safetensors"
            for width, variant in ((96, "lite"), (192, "full"), (48, None)):
                save_file({"bb.patch_embed.proj.weight": np.zeros((width, 3, 4, 4), np.float32),
                           "decoder.conv_out1.0.weight": np.zeros(1, np.float32)}, str(path))
                if variant:
                    self.assertEqual(biref.architecture_for(path), variant)
                else:
                    with self.assertRaises(ValueError):
                        biref.architecture_for(path)

    def test_birefnet_invert_preserves_transparency(self):
        image = Image.new("RGBA", (2, 1), (20, 30, 40, 100))
        output = biref.compose(image, Image.frombytes("L", image.size, bytes([255, 0])), True)
        self.assertEqual(output["mask"].tobytes(), bytes([0, 100]))
        self.assertEqual(output["out"].getchannel("A").tobytes(), output["mask"].tobytes())

    def test_kandinsky_requires_separate_components_and_native_bf16(self):
        def ref(kind):
            return QwenCheckpoint(kind, Path("test.safetensors"), (0, 0), 0, 0)

        image = Image.new("RGB", (40, 20))
        model, vae = ref("diffusion_model"), ref("vae")
        with self.assertRaises(ValueError):
            sr.render(image, vae, model, 2, 4, checkpoint=Mock())
        with patch.object(torch.cuda, "is_available", return_value=True), \
                patch.object(torch.cuda, "is_bf16_supported", return_value=False):
            with self.assertRaisesRegex(ValueError, "BF16"):
                sr.render(image, model, vae, 2, 4, checkpoint=Mock())
