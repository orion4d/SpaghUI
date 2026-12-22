"""MaskPro and the native SAM 3.1 node agree on masks without loading weights."""
import asyncio
import json
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
from unittest.mock import patch
from urllib.parse import quote

from PIL import Image

import spaghui_app
from node_extensions import Request
from nodes import orion4d_maskpro as editor
from nodes.sam31 import WEIGHTS, images


class MaskProSamTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGBA", (16, 12), (255, 255, 255, 255))
        self.shape = Image.new("L", self.image.size)
        self.shape.paste(255, (2, 1, 10, 9))
        import numpy as np
        from safetensors.numpy import save_file

        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        for setting in (patch.object(editor, "ROOT", self.root / "private"),
                        patch("model_paths.MODEL_ROOT", self.root / "models"),
                        patch("model_paths.read_settings", return_value={"root": "", "folders": {}})):
            setting.start()
            self.addCleanup(setting.stop)
        self.weights = self.root / "models" / "diffusion_models" / WEIGHTS
        self.weights.parent.mkdir(parents=True)
        save_file({"tracker.model.output_valid_embed": np.zeros(1),
                   "backbone.interactive_convs.0.weight": np.ones(1)}, str(self.weights))
        save_file({"unrelated": np.zeros(1)}, str(self.weights.with_name("sam31_other.safetensors")))

    def test_browse_and_remember_weights(self):
        external = self.root / "other name.safetensors"
        self.weights.rename(external)
        self.assertEqual(editor.sam31_models(), [])
        request = Request("/api/maskpro/sam31/pick", b"{}", {})
        with patch("spaghui_app.server.pick_directory", return_value=str(external)):
            reply = asyncio.run(editor.sam31_pick(request))
        self.assertEqual(json.loads(reply.body)["models"][0]["path"], str(external))
        with patch("spaghui_app.server.pick_directory", return_value=""):
            self.assertEqual(json.loads(asyncio.run(editor.sam31_pick(request)).body), {})
        with self.assertRaises(ValueError):
            editor.remember_sam31(self.weights.with_name("sam31_other.safetensors"))
        self.assertEqual(editor.saved_sam31(), external)
        self.assertEqual(len(editor.sam31_models()), 1)
        external.rename(self.weights)
        self.assertEqual(editor.sam31_models()[0]["path"], WEIGHTS)

    def test_shared_library(self):
        shared = self.root / "shared"
        target = shared / "sam3" / "sam3.1.safetensors"
        target.parent.mkdir(parents=True)
        self.weights.rename(target)
        with patch("model_paths.read_settings", return_value={"root": str(shared), "folders": {}}):
            self.assertEqual(editor.sam31_models()[0]["path"], str(target))

    def interactive(self, marks):
        options = {"path": WEIGHTS, "selection": json.dumps(marks), "refine": True}
        request = Request("/api/maskpro/sam31/interactive", editor.png(self.image), {},
                          headers={"X-MaskPro-Settings": quote(json.dumps(options))})
        return asyncio.run(editor.sam31_interactive(request))

    def test_interactive(self):
        marks = {"points": [[.2, .4, 1], [.8, .6, 0]], "boxes": [[.1, .2, .7, .8]]}
        result = (self.shape, self.image, self.image, 2, 1, 8, 8, 1, .95)
        with patch.object(images, "interactive", return_value=result) as segment:
            reply = self.interactive(marks)
        self.assertEqual(json.loads(segment.call_args.args[3]), marks)
        self.assertTrue(segment.call_args.args[4])
        self.assertEqual(reply.headers["X-SAM-Count"], "1")
        self.assertEqual(editor.read_png(reply.body).getpixel((4, 4)), 0)

    def test_invalid_guides_do_not_load_model(self):
        with patch.object(images, "resolve") as resolve:
            for marks in ({}, {"points": [[.2, .4, 0]]}, {"boxes": [[.9, .7, .1, .2]]}):
                with self.subTest(marks=marks), self.assertRaises(ValueError):
                    self.interactive(marks)
            resolve.assert_not_called()

    def cutout(self, **params):
        settings = {"path": WEIGHTS, "prompt": "sun", **params}
        request = Request("/api/maskpro/sam31", editor.png(self.image), {},
                          headers={"X-MaskPro-Settings": quote(json.dumps(settings))})
        with patch.object(images, "resolve", return_value=(None, "cpu")), \
             patch.object(images, "detections", return_value={"sun": [(.9, self.shape)]}):
            return asyncio.run(editor.sam31_cutout(request))

    def test_mask_round_trip(self):
        response = self.cutout()
        self.assertEqual(response.headers["X-SAM-Count"], "1")
        paint = editor.read_png(response.body)
        self.assertEqual(paint.getpixel((4, 4)), 0)
        self.assertEqual(paint.getpixel((0, 0)), 255)
        with TemporaryDirectory() as folder, patch.object(editor, "PROJECTS", Path(folder)):
            project = {"version": 2, "width": 16, "height": 12, "layers": [{"id": "background"}]}
            key = editor.save_project(project, paint)
            saved = editor.process({"project": key}, self.image)
            self.assertEqual(saved["mask"].tobytes(), self.shape.tobytes())
            self.assertEqual(saved["image_rgba"].getchannel("A").tobytes(), self.shape.tobytes())

    def test_inversion_and_empty_result(self):
        self.assertEqual(editor.read_png(self.cutout(invert=True).body).tobytes(), self.shape.tobytes())
        self.shape.paste(0, (0, 0, *self.image.size))
        self.assertEqual(self.cutout().status, 422)

    def test_model_and_settings_validation(self):
        self.assertEqual([model["path"] for model in editor.sam31_models()], [WEIGHTS])
        for settings in ({"path": "../model.safetensors"}, {"device": "invalid"},
                         {"threshold": "bad"}, {"prompt": " "}, {"index": 2}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                self.cutout(**settings)
