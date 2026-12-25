"""Update sources, archived installs and offline rollback. No remote or pip required."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from spaghui_app import updates
from spaghui_app import update_archive as archives


class UpdateTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.files = {"VERSION": b"0.1.8-dev", "app.py": b"original", "requirements.txt": b"",
                      "spaghui_app/launcher.py": b"", "spaghui_app/server.py": b"",
                      "workflow/demo.json": b"personal"}
        for name, value in self.files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(value)
        self.backing = self.root / "data/updates/source.sha256"
        self.backing.parent.mkdir(parents=True)
        self.backing.write_text("".join(f"{archives.digest(v)}  {k}\n" for k, v in self.files.items()))
        self.zip = self.root / "release.zip"
        archives.write_archive(self.zip, {**self.files, "VERSION": b"0.1.7", "workflow/demo.json": b"sample"})
        self.manager = updates.UpdateManager(self.root)

    def test_check_dev_and_releases(self):
        with patch.object(updates, "repository_head", return_value="a" * 40), patch.object(
            updates, "release_listing", return_value=[{"id": "0.1.7", "label": "0.1.7"}]
        ):
            self.manager._check()
        status = self.manager.status()
        self.assertEqual(status["version"], "0.1.8-dev")
        self.assertFalse(status["updateAvailable"])
        self.assertEqual([i["id"] for i in status["versions"]], ["latest", "0.1.7"])
        self.assertGreater(updates.version_number("v0.1.8"), updates.version_number(status["version"]))

    def test_offline_downgrade_and_restore(self):
        choice = self.manager.select_zip(self.zip)["localZip"]
        self.manager._apply(choice["id"])
        self.assertEqual(updates.read_version(self.root), "0.1.7")
        previous = updates.UpdateManager(self.root)
        previous._apply(previous.status()["backups"][0]["id"])
        self.assertEqual(updates.read_version(self.root), "0.1.8-dev")
        self.assertEqual((self.root / "workflow/demo.json").read_bytes(), b"personal")

    def test_changed_zip_refused(self):
        choice = self.manager.select_zip(self.zip)["localZip"]
        self.zip.write_bytes(b"replaced")
        with self.assertRaisesRegex(ValueError, "ZIP changed"):
            self.manager._apply(choice["id"])
        self.assertEqual(updates.read_version(self.root), "0.1.8-dev")

    def test_protect_local_changes(self):
        choice = self.manager.select_zip(self.zip)["localZip"]
        (self.root / "app.py").write_bytes(b"edited")
        with self.assertRaisesRegex(ValueError, "Local application changes"):
            self.manager._apply(choice["id"])
        self.assertEqual((self.root / "app.py").read_bytes(), b"edited")

    def test_personal_folders_are_never_release_targets(self):
        for path in ("lists/_perso/item.txt", "workflow/_PERSO/file.json", "site/index.html"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                archives.managed_name(path)
        self.assertEqual(archives.managed_name("lists/Starter/demo.txt"), "lists/Starter/demo.txt")

    def test_source_archive_requires_a_release_manifest_for_local_install(self):
        import zipfile
        with zipfile.ZipFile(self.zip, "w") as archive:
            for name, raw in self.files.items():
                archive.writestr("SpaghUI-main/" + name, raw)
        with self.assertRaisesRegex(ValueError, "MANIFEST"):
            self.manager.select_zip(self.zip)
        self.assertEqual(archives.unpack(self.zip, repository=True), self.files)

    def test_invalid_archive_refused(self):
        self.zip.write_bytes(b"not a zip")
        with self.assertRaises(ValueError):
            self.manager.select_zip(self.zip)
        self.assertIsNone(self.manager.status()["localZip"])


    def test_git_local_changes_allow_listing_but_prevent_install(self):
        local = {**self.manager.cached, "mode": "git", "dirty": True, "revision": "a" * 40}
        with patch.object(self.manager, "_local", return_value=local), patch.object(
            self.manager, "_default_branch", return_value="main"
        ), patch.object(self.manager, "_git", side_effect=["", "a" * 40, "0.1.7", "b" * 40]), patch.object(
            updates, "release_listing", return_value=[{"id": "0.1.7", "label": "0.1.7"}]
        ):
            self.manager._check()
            self.assertEqual(len(self.manager.status()["versions"]), 2)
            with self.assertRaisesRegex(ValueError, "Local tracked files"):
                self.manager._apply("latest")
