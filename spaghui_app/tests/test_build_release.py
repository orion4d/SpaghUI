"""Exercise release checks against small, local Git repositories."""
import hashlib
import io
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from scripts import build_release


@unittest.skipUnless(shutil.which("git"), "Git is required to build releases")
class ReleaseTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.enterContext(patch.dict(build_release.BINARY_ASSETS, {}, clear=True))
        self.ci = self.enterContext(patch.object(build_release, "os"))
        self.ci.environ = {"GITHUB_REF_TYPE": "tag", "GITHUB_REF_NAME": "1.2.3"}
        self.enterContext(redirect_stdout(io.StringIO()))
        self.git("init", "-q")
        self.write(".gitignore", ".env\n*.log\n/dist/\n")
        self.write("VERSION", "1.2.3\n")
        for name in ("app.py", "requirements.txt", "spaghui_app/launcher.py", "spaghui_app/server.py"):
            self.write(name, "")
        self.write("workflow/example.json", '{"nodes":[{"params":{"asset":"demo"}}]}')

    def git(self, *args):
        build_release.git(self.root, "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                          "-c", "commit.gpgsign=false", *args)

    def write(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def commit(self):
        self.git("add", "-f", ".")
        self.git("commit", "-qm", "Fixture")

    def test_release_contains_only_tracked_sources_and_generated_manifest(self):
        self.commit()
        self.write("docs/.env", "private")
        self.write("site/index.html", "local")
        self.write("workflow/custom.json", "{}")
        archive = build_release.build(self.root)
        files, checksums = build_release.read_archive(archive)
        self.assertIn("workflow/example.json", files)
        self.assertEqual(set(checksums), set(files) - {"MANIFEST.sha256"})
        for name in ("docs/.env", "site/index.html", "workflow/custom.json"):
            self.assertNotIn(name, files)
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        sums = archive.with_name("SpaghUI-1.2.3-SHA256SUMS.txt")
        self.assertEqual(sums.read_text().split(), [digest, archive.name])
        with self.assertRaisesRegex(ValueError, "already has an archive"):
            build_release.build(self.root)

    def test_development_version_is_rejected(self):
        self.write("VERSION", "1.2.3-dev")
        self.commit()
        with self.assertRaisesRegex(ValueError, "numeric release"):
            build_release.build(self.root)

    def test_wrong_release_tag_is_rejected(self):
        self.commit()
        self.ci.environ["GITHUB_REF_NAME"] = "1.2.2"
        with self.assertRaisesRegex(ValueError, "release tag"):
            build_release.build(self.root)

    def test_force_added_ignored_file_is_rejected(self):
        self.write("docs/.env", "private")
        self.commit()
        with self.assertRaisesRegex(ValueError, "ignore rules"):
            build_release.build(self.root)

    def test_tracked_manifest_is_rejected_even_without_ignore_rule(self):
        self.write("MANIFEST.sha256", "stale")
        self.commit()
        with self.assertRaisesRegex(ValueError, "manifest"):
            build_release.build(self.root)

    def test_tokenizer_json_is_also_checked_for_personal_paths(self):
        self.write("nodes/demo/tokenizer.json", '{"path":"C:' + '/Users/example/file"}')
        self.commit()
        with self.assertRaisesRegex(ValueError, "Personal path"):
            build_release.build(self.root)

    def test_nested_personal_workflow_image_is_rejected(self):
        self.write("workflow/private.json", '{"nodes":[{"params":{"asset":"private.png"}}]}')
        self.commit()
        with self.assertRaisesRegex(ValueError, "Personal image"):
            build_release.build(self.root)
