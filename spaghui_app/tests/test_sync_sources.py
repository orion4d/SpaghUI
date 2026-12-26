"""Offline tests using two temporary installations and a local-only Git repository."""
import json
from pathlib import Path
import tempfile
import unittest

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
        self.commit()

    def commit(self):
        sync.git(self.repo, "add", "-A")
        sync.git(self.repo, "-c", "user.name=Test", "-c", "user.email=test@example.org",
                 "-c", "commit.gpgsign=false", "commit", "-qm", "test")

    def plan(self, direction="from-git"):
        return sync.compare(self.repo, self.dev, direction)

    def baseline(self):
        state = {"repo": str(self.repo.resolve()), "files": self.plan().common}
        write(sync.local_folder(self.dev) / "base.json", json.dumps(state).encode())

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
            write(root / "old.txt", b"ignored")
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
