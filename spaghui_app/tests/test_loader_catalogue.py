"""Exercise the shipped catalogue against an empty, offline model library."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import spaghui_app
import model_paths
from spaghui_app.model_manager import ModelManager


class LoaderCatalogueTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        paths = patch.multiple(model_paths, MODEL_ROOT=root / "models", SETTINGS=root / "settings.json")
        paths.start()
        self.addCleanup(paths.stop)
        self.manager = ModelManager(root)
        self.manager.engine_types = ("pytorch", "load_upscale_model", "tensorrt")
        self.assertFalse(self.manager.catalog_error, self.manager.catalog_error)

    def test_empty_loader_choices(self):
        for kind in [*self.manager.workflow_fields(), "model_only_lora_stack"]:
            if kind == "tensorrt":
                continue
            with self.subTest(kind=kind):
                node = {"id": "cluster/one", "type": kind, "params": {}}
                items = self.manager.workflow({"nodes": [node], "inspect": node["id"]})["missing"]
                self.assertTrue(items)
                for item in items:
                    ids = ([item["asset"]] if item["asset"] else []) + item.get("alternatives", [])
                    self.assertTrue(ids)
                    self.assertEqual(len(ids), len(set(ids)))
                    for key in ids:
                        self.assertEqual(self.manager.assets[key]["folder"], item["folder"])

    def test_preprocessor_and_depth_have_different_choices(self):
        choices = self.manager.loader_choices
        self.assertEqual(choices("controlnet_depth", "diffusion_models"), ["controlnet_depth_v2"])
        self.assertGreater(len(choices("depth_anything_v2", "diffusion_models")), 1)
        self.assertNotIn("controlnet_depth_v2", choices("depth_anything_3", "diffusion_models"))

    def test_targeted_change_and_connected_field(self):
        nodes = [{"id": name, "type": "load_vae", "params": {"path": ""}} for name in ("a", "b")]
        item, = self.manager.workflow({"nodes": nodes, "inspect": "b"})["missing"]
        self.assertEqual([b["node"] for b in item["bindings"]], ["b"])
        nodes[1]["connected"] = ["path"]
        self.assertEqual(self.manager.workflow({"nodes": nodes, "inspect": "b"})["missing"], [])
