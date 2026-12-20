"""H3 Final Decode results with synthetic metadata, no GPU or decoder needed."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from spaghui_app import mcp_results


class FinalOptionsTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve() / "outputs"
        self.movie = self.root / "H3" / "joined.mp4"
        self.movie.parent.mkdir(parents=True)
        self.movie.write_bytes(b"movie")

    def collect(self, info, **params):
        report = mcp_results.Report(self.root)
        context = SimpleNamespace(ui={"h3_preview_info": [info]}, params=params)
        with patch.object(mcp_results, "_probe", return_value={"frames": 720}):
            report.collect("final", context, {"video": mcp_results.VideoReferenceFile(self.movie)})
        status = {"state": "completed", "saved": ["H3/joined.mp4"]}
        report.add_to(status, mcp=True)
        self.assertEqual(status["state"], "completed")
        self.assertNotIn(str(self.root), str(status))
        video, = status["generation"]["videos"]
        self.assertEqual(video["frames"], 720)
        return status, video

    def test_partial_failures_keep_movie_and_hide_raw_errors(self):
        info = {name + "_error": "secret traceback" for name in
                ("face_refine", "relayvsr_x2", "project_autosave", "individual_clips")}
        status, video = self.collect(info)
        self.assertEqual(status["saved"], ["H3/joined.mp4"])
        self.assertNotIn("secret", json.dumps(status))
        self.assertEqual(len(video["warnings"]), 4)
        self.assertEqual([o["status"] for o in video["options"].values()], ["failed"] * 4)

    def test_verified_exports_and_reused_relay(self):
        archive = self.movie.with_suffix(".ext")
        archive.write_bytes(b"project")
        folder = self.movie.parent / "joined_clips"
        folder.mkdir()
        for i in range(1, 4):
            (folder / f"joined_clip_{i:03}.mp4").write_bytes(b"clip")
        status, video = self.collect(dict(
            project_autosave_path=str(archive), individual_clips_dir=str(folder),
            individual_clips_count=3, relayvsr_x2_ready=True,
            relayvsr_x2_reused=True, face_refine_ready=True))
        self.assertEqual(status["saved"], ["H3/joined.mp4", "H3/joined.ext"])
        self.assertEqual(video["options"]["save_individual_clips"], {
            "status": "ok", "directory": "H3/joined_clips", "count": 3})
        self.assertTrue(video["options"]["relayvsr_x2"]["reused"])
        self.assertFalse(video["warnings"])

    def test_pending_options_and_disabled_options_are_distinct(self):
        _, video = self.collect({}, relayvsr_x2=True, face_refine_enabled=False,
                                auto_save_project=True, save_individual_clips=False)
        self.assertEqual(video["options"]["relayvsr_x2"]["status"], "unconfirmed")
        self.assertEqual(video["options"]["auto_save_project"]["status"], "unconfirmed")
        self.assertEqual(video["options"]["face_refine_enabled"]["status"], "off")
        self.assertEqual(video["options"]["save_individual_clips"]["status"], "off")
        self.assertFalse(video["warnings"])

    def test_invalid_archive_or_editor_temporary_is_never_published(self):
        temp = self.root / "_editor_sync_temp" / "editor_sync_1234"
        temp.mkdir(parents=True)
        outside = self.root.parent / "outside.ext"
        outside.write_bytes(b"project")
        for archive in (outside, self.movie, self.root / "missing.ext", "invalid\0name"):
            status, video = self.collect(dict(
                project_autosave_path=str(archive), individual_clips_dir=str(temp),
                individual_clips_count=3, video_editor_batch={"editor_temp_dir": str(temp)}))
            self.assertEqual(status["saved"], ["H3/joined.mp4"])
            self.assertNotIn("editor_sync", str(status))
            self.assertEqual(len(video["warnings"]), 2)

    def test_public_temp_folders_keep_exports_and_warnings(self):
        for name in ("temp", "tmp", "Home/TMP/temp"):
            with self.subTest(folder=name):
                folder = self.root / name
                folder.mkdir(parents=True)
                self.movie = folder / "joined.mp4"
                self.movie.write_bytes(b"movie")
                archive = self.movie.with_suffix(".ext")
                archive.write_bytes(b"project")
                clips = folder / "joined_clips"
                clips.mkdir()
                (clips / "joined_clip_001.mp4").write_bytes(b"clip")
                status, video = self.collect(dict(
                    project_autosave_path=str(archive), individual_clips_dir=str(clips),
                    individual_clips_count=1, relayvsr_x2_error="upscale unavailable"))
                self.assertEqual(status["saved"], [
                    "H3/joined.mp4", f"{name}/joined.mp4", f"{name}/joined.ext"])
                self.assertEqual(video["options"]["save_individual_clips"]["directory"],
                                 f"{name}/joined_clips")
                self.assertEqual(video["options"]["relayvsr_x2"]["status"], "failed")
                self.assertEqual(len(video["warnings"]), 1)

    def test_temp_folder_still_excludes_staging_files(self):
        for name in ("tmp/.partial.mp4", "temp/film.tmp.mp4", "temp/_editor_sync_temp/a.mp4",
                     "tmp/h3_motion_preview_1.mp4", "tmp/editor_sync_1/a.mp4", "temp/film.tmp"):
            with self.subTest(file=name):
                path = self.root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"staging")
                self.assertIsNone(mcp_results._output(self.root, path))

    def test_face_refine_preview_failure_is_not_an_export_failure(self):
        _, video = self.collect(dict(face_refine_ready=False,
                                     face_refine_warning="Corrected export saved; corrected preview unavailable."))
        self.assertEqual(video["options"]["face_refine_enabled"]["status"], "ok")
        self.assertEqual(len(video["warnings"]), 1)
