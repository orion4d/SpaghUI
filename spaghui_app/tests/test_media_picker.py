"""Regression coverage for native media selection, with no GUI or real user data."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import spaghui_app
from spaghui_app import media_picker as picker


class PickerTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        state = patch.multiple(picker, MEDIA_DIRS=self.root / "prefs.json", MEDIA_LAST_SUCCESS={})
        state.start()
        self.addCleanup(state.stop)

    def test_bad_preferences_and_missing_directories(self):
        for value in ("{", "[]", '{"image":false}', '{"image":"relative"}',
                      json.dumps({"image": str(self.root / "missing")})):
            picker.MEDIA_DIRS.write_text(value, encoding="utf-8")
            self.assertEqual(picker.media_start("image", self.root), self.root)

    def test_independent_folders_and_late_import(self):
        for i, kind in enumerate(("image", "audio", "video", *picker.DEPTH_PICKERS)):
            folder = self.root / f"média {i}"
            folder.mkdir()
            picker.remember_media_directory(kind, folder, 2)
            picker.remember_media_directory(kind, self.root, 1)
        for i, kind in enumerate(("image", "audio", "video", *picker.DEPTH_PICKERS)):
            self.assertEqual(picker.media_start(kind, None), self.root / f"média {i}")

    def test_cancel_and_filter(self):
        with patch.object(picker, "run_picker", return_value=(None, 1)) as dialog:
            with self.assertRaisesRegex(ValueError, "Invalid video"):
                picker.pick_media("video", ".exe")
            dialog.assert_not_called()
            self.assertEqual(picker.pick_media("video", ".MP4, .mov"), {})
            self.assertEqual(dialog.call_args.args[-1], (".mp4", ".mov"))
            self.assertEqual(picker.depth_weights("depth_anything_3", True), {"path": None})
        self.assertFalse(picker.MEDIA_DIRS.exists())

    def test_image_remembered_only_after_success(self):
        path = self.root / "sample.png"
        path.write_bytes(b"sample")
        with patch.object(picker, "run_picker", return_value=(str(path), 1)), \
                patch.object(picker, "store_asset", side_effect=[ValueError("decode"), {"asset": "a"}]):
            with self.assertRaisesRegex(ValueError, "decode"):
                picker.pick_media("image")
            self.assertIsNone(picker.media_start("image", None))
            self.assertEqual(picker.pick_media("image"), {
                "asset": "a", "label": path.name, "directory": str(self.root)})
            self.assertEqual(picker.media_start("image", None), self.root)

    def test_dialog_lock_released_after_failure(self):
        with patch.object(picker.subprocess, "run") as run:
            with picker.PICKER_LOCK, self.assertRaisesRegex(ValueError, "already open"):
                picker.pick_directory(self.root, "Test")
            run.assert_not_called()
            run.return_value.returncode = 1
            with self.assertRaisesRegex(ValueError, "unavailable"):
                picker.pick_directory(self.root, "Test")
            run.return_value.returncode = 0
            run.return_value.stdout = json.dumps(str(self.root))
            self.assertEqual(picker.pick_directory(self.root, "Test"), str(self.root))
