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

    def test_depth_catalogue_families_and_cross_family_selection(self):
        for kind, asset in (("depth_anything_v2", "depth_anything_v2_vitb_fp16"),
                            ("depth_anything_3", "depth_anything_3_small"),
                            ("video_depth_anything", "video_depth_anything_small")):
            with self.subTest(kind=kind):
                path = self.manager.assets[asset]["file"]
                node = {"id": "depth", "type": kind, "params": {"path": path}}
                item, = self.manager.workflow({"nodes": [node]})["missing"]
                self.assertEqual(item["asset"], asset)
                choices = self.manager.loader_choices(kind, "diffusion_models")
                self.assertTrue(item["alternatives"])
                self.assertTrue(set(item["alternatives"]).issubset(choices))
                other = "depth_anything_3_small" if kind == "depth_anything_v2" else "controlnet_depth_v2"
                node["params"]["path"] = self.manager.assets[other]["file"]
                mismatch, = self.manager.workflow({"nodes": [node]})["missing"]
                self.assertIsNone(mismatch["asset"])
                self.assertNotIn(other, mismatch["alternatives"])

    def test_ernie_and_kandinsky_loaders_share_no_implicit_defaults(self):
        for assets in (("ernie_base_int8", "ernie_ministral", "fluxvae"),
                       ("ernie_turbo_bf16", "ernie_ministral", "fluxvae"),
                       ("imagesr_20_transformer", "imagesr_20_vae")):
            nodes = []
            for key in assets:
                asset = self.manager.assets[key]
                kind = {"vae": "load_vae", "text_encoders": "load_text_encoder",
                        "diffusion_models": "load_diffusion_model"}[asset["folder"]]
                nodes.append({"id": key, "type": kind, "params": {"path": asset["file"]}})
            with self.subTest(assets=assets):
                items = self.manager.workflow({"nodes": nodes})["missing"]
                self.assertCountEqual([item["asset"] for item in items], assets)
                self.assertTrue(all(item["bindings"][0]["node"] == item["asset"] for item in items))

    def test_duplicate_missing_file_keeps_only_active_bindings(self):
        nodes = [{"id": name, "type": "load_vae", "params": {"path": "flux2-vae.safetensors"}}
                 for name in ("first", "second", "muted", "skipped")]
        nodes[2]["mode"] = "mute"
        nodes[3]["mode"] = "bypass"
        item, = self.manager.workflow({"nodes": nodes})["missing"]
        self.assertCountEqual([entry["node"] for entry in item["bindings"]], ["first", "second"])

    def test_truncated_weights_are_not_installed_models(self):
        asset = self.manager.assets["imagesr_20_vae"]
        path = model_paths.MODEL_ROOT / asset["folder"] / asset["file"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"partial")
        node = {"id": "vae", "type": "load_vae", "params": {"path": asset["file"]}}
        item, = self.manager.workflow({"nodes": [node]})["missing"]
        self.assertEqual(item["asset"], "imagesr_20_vae")
        self.assertTrue(item["reason"])
