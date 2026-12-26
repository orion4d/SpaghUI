"""Offline tests using two temporary installations and a local-only Git repository."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts import sync_sources as sync


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


class SyncTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name) / "Git checkout"
        self.dev = Path(tmp.name) / "Dev install"
        for root in self.repo, self.dev:
            for name in ("app.py", "VERSION", "spaghui_app/server.py"):
                write(root / name, b"initial\n")
        sync.git(self.repo, "init", "-q")
        sync.git(self.repo, "config", "core.autocrlf", "false")
        self.commit()

    def commit(self):
        sync.git(self.repo, "add", "-A")
        sync.git(self.repo, "-c", "user.name=Test", "-c", "user.email=test@example.org",
                 "-c", "commit.gpgsign=false", "commit", "-qm", "test")

    def plan(self, direction="from-git"):
        return sync.compare(self.repo, self.dev, direction)

    def baseline(self):
        plan = self.plan()
        sync.apply(plan, plan.token())

    def test_preview_is_read_only_and_ignores_checkout_line_endings(self):
        write(self.dev / "app.py", b"initial\r\n")
        write(self.repo / "nodes/new/node.py", b"new")
        self.commit()
        plan = self.plan()
        self.assertEqual(len(plan.common), 3)
        self.assertEqual(list(plan.changes), ["nodes/new/node.py"])
        self.assertFalse((self.dev / "nodes").exists())
        self.assertFalse((self.dev / "000-dev").exists())

    def test_private_paths_never_selected_even_if_tracked(self):
        for name in ("site/index.html", "lists/demo.txt", "workflow/demo.json", "data/user.json",
                     "nodes/custom/presets/a.json", "nodes/orion4d_metaprompt/lists/Starter/a.txt",
                     "nodes/n/.env", "nodes/n/model.safetensors", "MANIFEST.sha256",
                     "nodes/orion4d_metaprompt/vision_presets/a.json", "000-dev/debug.py"):
            self.assertFalse(sync.public_source(name), name)
            write(self.repo / name, b"private")
        self.commit()
        write(self.dev / "nodes/local.py", b"unpublished")
        write(self.repo / "nodes/untracked.py", b"uncommitted")
        for direction in ("from-git", "to-git"):
            plan = self.plan(direction)
            self.assertFalse(plan.changes or plan.conflicts)
            self.assertEqual(len(plan.common), 3)

    def test_first_difference_and_two_sided_edits_are_conflicts(self):
        write(self.dev / "app.py", b"local")
        self.assertIn("app.py", self.plan("to-git").conflicts)
        write(self.dev / "app.py", b"initial\n")
        self.baseline()
        write(self.dev / "app.py", b"local")
        self.assertIn("app.py", self.plan("to-git").changes)
        self.assertIn("app.py", self.plan().conflicts)
        write(self.repo / "app.py", b"contribution")
        self.commit()
        for direction in ("from-git", "to-git"):
            self.assertEqual(self.plan(direction).conflicts["app.py"], "both copies changed")

    def test_removed_files_are_never_deleted_or_recreated(self):
        for root in self.repo, self.dev:
            write(root / "docs/old.md", b"old")
            write(root / "docs/missing.md", b"old")
        self.commit()
        self.baseline()
        (self.repo / "docs/old.md").unlink()
        (self.dev / "docs/missing.md").unlink()
        self.commit()
        plan = self.plan()
        self.assertEqual(plan.retired, ["docs/old.md"])
        self.assertIn("docs/missing.md", plan.conflicts)
        self.assertFalse(plan.changes)
        self.assertTrue((self.dev / "docs/old.md").exists())

    def test_reject_dirty_repository_and_overlapping_roots(self):
        with self.assertRaises(ValueError):
            sync.compare(self.repo, self.repo, "to-git")
        write(self.repo / "app.py", b"pending")
        with self.assertRaisesRegex(ValueError, "local changes"):
            self.plan()

    def test_linked_source_or_state_refused(self):
        try:
            (self.dev / "000-dev").symlink_to(self.repo, target_is_directory=True)
        except OSError:
            self.skipTest("Creating symbolic links is unavailable")
        with self.assertRaises(ValueError):
            self.plan()
        (self.dev / "000-dev").unlink()
        write(self.repo / "docs/new.md", b"new")
        self.commit()
        (self.dev / "docs").symlink_to(self.repo, target_is_directory=True)
        with self.assertRaises(ValueError):
            self.plan()

    def test_round_trip_with_backup_and_untracked_files(self):
        write(self.dev / "app.py", b"initial\r\n")
        self.baseline()
        write(self.repo / "app.py", b"from upstream")
        write(self.repo / "nodes/added/script.py", b"added")
        write(self.repo / "workflow/example.json", b"public")
        self.commit()
        write(self.dev / "workflow/example.json", b"private")
        write(self.dev / "site/index.html", b"private")
        plan = self.plan()
        sync.apply(plan, plan.token())
        backup, = sync.local_folder(self.dev).glob("backup-*")
        self.assertEqual((backup / "originals/app.py").read_bytes(), b"initial\r\n")
        self.assertEqual((self.dev / "app.py").read_bytes(), b"from upstream")
        self.assertEqual((self.dev / "nodes/added/script.py").read_bytes(), b"added")
        self.assertEqual((self.dev / "workflow/example.json").read_bytes(), b"private")
        write(self.dev / "app.py", b"from development")
        reverse = self.plan("to-git")
        sync.apply(reverse, reverse.token())
        self.assertEqual((self.repo / "app.py").read_bytes(), b"from development")
        self.assertEqual((self.repo / "workflow/example.json").read_bytes(), b"public")
        self.assertFalse((self.repo / "site").exists())
        self.assertEqual(sync.git(self.repo, "status", "--porcelain").strip(), b"M app.py")
        self.assertEqual(sync.git(self.repo, "rev-parse", "HEAD").decode().strip(), plan.head)

    def test_stale_preview_and_modified_target(self):
        self.baseline()
        write(self.dev / "app.py", b"first edit")
        plan = self.plan("to-git")
        write(self.dev / "app.py", b"second edit")
        with self.assertRaisesRegex(ValueError, "expired"):
            sync.apply(self.plan("to-git"), plan.token())
        plan = self.plan("to-git")
        write(self.repo / "app.py", b"concurrent")
        with self.assertRaisesRegex(ValueError, "changed"):
            sync.apply(plan, plan.token())
        self.assertEqual((self.repo / "app.py").read_bytes(), b"concurrent")

    def test_failure_after_writes_restores_original_and_removes_only_new_files(self):
        self.baseline()
        folder = sync.local_folder(self.dev)
        state = (folder / "base.json").read_bytes()
        write(self.repo / "app.py", b"update")
        write(self.repo / "docs/new.md", b"new")
        self.commit()
        plan = self.plan()
        with patch.object(sync, "save_baseline", side_effect=OSError("disk full")), self.assertRaises(OSError):
            sync.apply(plan, plan.token())
        self.assertFalse((self.dev / "docs/new.md").exists())
        self.assertEqual((self.dev / "app.py").read_bytes(), b"initial\n")
        self.assertEqual((folder / "base.json").read_bytes(), state)
        self.assertFalse((folder / "sync.lock").exists())

    def test_busy_or_invalid_state_blocks_copy(self):
        self.baseline()
        folder = sync.local_folder(self.dev)
        plan = self.plan()
        write(folder / "sync.lock", b"busy")
        with self.assertRaises(FileExistsError):
            sync.apply(plan, plan.token())
        self.assertTrue((folder / "sync.lock").exists())
        write(folder / "base.json", json.dumps({"repo": "other", "files": {}}).encode())
        with self.assertRaises(ValueError):
            self.plan()

    def test_command_line_preview_and_confirmation(self):
        cmd = [sys.executable, "-B", sync.__file__, "from-git",
               "--repo", str(self.repo), "--dev", str(self.dev)]
        preview = subprocess.check_output(cmd)
        self.assertIn(b"Preview only", preview)
        self.assertFalse(sync.local_folder(self.dev).exists())
        token = preview.split()[-1].decode()
        subprocess.check_output(cmd + ["--apply", token])
        self.assertTrue((sync.local_folder(self.dev) / "base.json").is_file())
        write(self.repo / "app.py", b"new")
        self.commit()
        stale = subprocess.run(cmd + ["--apply", token], capture_output=True)
        self.assertEqual(stale.returncode, 2)
        self.assertEqual((self.dev / "app.py").read_bytes(), b"initial\n")

    def test_never_overwrite_an_external_edit_during_rollback(self):
        self.baseline()
        write(self.repo / "app.py", b"new")
        self.commit()
        plan = self.plan()

        def interrupted(*args):
            write(self.dev / "app.py", b"concurrent")
            raise OSError("interrupted")

        with patch.object(sync, "save_baseline", side_effect=interrupted):
            with self.assertRaisesRegex(ValueError, "Manual recovery"):
                sync.apply(plan, plan.token())
        self.assertEqual((self.dev / "app.py").read_bytes(), b"concurrent")
        backup, = sync.local_folder(self.dev).glob("backup-*")
        self.assertEqual((backup / "originals/app.py").read_bytes(), b"initial\n")
