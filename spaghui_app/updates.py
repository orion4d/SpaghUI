"""Application updates from Git or published ZIP releases; no model dependencies."""
from collections import deque
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from uuid import uuid4

from . import update_archive as archives

REPOSITORY = "orion4d/SpaghUI"
TAG = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}")
SHA = re.compile(r"[a-f0-9]{40,64}")
GIT_ENV = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never"}

def redact(text):
    text = re.sub(r"(https?://)[^\s/@]+@", r"\1[redacted]@", str(text))
    return re.sub(r"\b(?:gh[pousr]_|hf_)[A-Za-z0-9]{20,}\b", "[redacted]", text)

def read_version(root):
    try:
        version = (root / "VERSION").read_text(encoding="utf-8").strip()
        if re.fullmatch(r"\d+\.\d+\.\d+(?:[-+][A-Za-z0-9.-]+)?", version):
            return version
    except OSError:
        pass
    return "0.1.2"

def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)

def release_listing(repository=REPOSITORY):
    request = Request(f"https://api.github.com/repos/{repository}/releases?per_page=50",
                      headers={"Accept": "application/vnd.github+json", "User-Agent": "SpaghUI-Updater"})
    try:
        with urlopen(request, timeout=20) as response:
            raw = response.read(2 * 1024 * 1024 + 1)
    except HTTPError as exc:
        if exc.code == 404:
            return []
        raise ValueError(f"GitHub could not list releases (HTTP {exc.code}).") from exc
    if len(raw) > 2 * 1024 * 1024:
        raise ValueError("The release listing is too large.")
    releases = json.loads(raw)
    if not isinstance(releases, list):
        raise ValueError("Invalid release listing.")
    result = []
    for item in releases:
        if item.get("draft") or item.get("prerelease") or not TAG.fullmatch(item.get("tag_name", "")):
            continue
        assets = [a for a in item.get("assets", []) if
                  re.fullmatch(r"SpaghUI-[A-Za-z0-9.+_-]+-Windows-x64\.zip", a.get("name", ""), re.I)]
        if not assets:
            continue
        asset = assets[0]
        address = asset.get("browser_download_url", "")
        parsed = urlsplit(address)
        if parsed.scheme != "https" or parsed.netloc != "github.com" or not parsed.path.startswith(f"/{repository}/releases/download/"):
            continue
        if asset.get("size", 0) > archives.MAX_ARCHIVE:
            continue
        result.append({"id": item["tag_name"], "label": item["tag_name"],
                       "published": item.get("published_at", ""), "url": address,
                       "digest": asset.get("digest")})
    return sorted(result, key=lambda x: x["published"], reverse=True)

def repository_head():
    request = Request(f"https://api.github.com/repos/{REPOSITORY}/commits/main",
                      headers={"Accept": "application/vnd.github.sha", "User-Agent": "SpaghUI-Updater"})
    with urlopen(request, timeout=20) as response:
        revision = response.read(128).decode("ascii").strip()
    if not SHA.fullmatch(revision):
        raise ValueError("Invalid main branch revision.")
    return revision


def version_number(version):
    match = re.fullmatch(r"v?(\d+)\.(\d+)\.(\d+)(-dev)?", version)
    return (*map(int, match.groups()[:3]), not match[4]) if match else (0, 0, 0, False)


def release_version(files):
    version = files["VERSION"].decode("utf-8").strip()
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise ValueError("Choose a numbered SpaghUI release ZIP.")
    return version


def same_source(a, b):
    # Windows release builds can have CRLF, including on GitHub Actions.
    return a == b or (b"\0" not in a and b"\0" not in b and
                      a.replace(b"\r\n", b"\n") == b.replace(b"\r\n", b"\n"))


def download_release(release, target):
    request = Request(release["url"], headers={"User-Agent": "SpaghUI-Updater"})
    total = 0
    with urlopen(request, timeout=45) as response, target.open("wb") as output:
        while chunk := response.read(256 * 1024):
            total += len(chunk)
            if total > archives.MAX_ARCHIVE:
                raise ValueError("Release ZIP exceeds 128 MiB.")
            output.write(chunk)
    expected = release.get("digest")
    if expected and expected.startswith("sha256:"):
        if archives.digest(target.read_bytes()) != expected.removeprefix("sha256:"):
            raise ValueError("The downloaded release checksum is incorrect.")

def install_requirements(root):
    if sys.prefix == sys.base_prefix:
        raise ValueError("Dependency updates require the SpaghUI virtual environment.")
    helper = root / "scripts/update_dependencies.py"
    args = [sys.executable, "-X", "utf8", "-B", str(helper)] if helper.is_file() else [
            sys.executable, "-m", "pip", "install", "-r", str(root / "requirements.txt")]
    subprocess.run(args, cwd=root, check=True, timeout=1800)


def complete_pending(root, installer=None):
    """Called by the lightweight launcher only after the previous server has exited."""
    root = Path(root).resolve()
    pending = root / "data/updates/pending.json"
    if not pending.is_file():
        return
    data = json.loads(pending.read_text(encoding="utf-8"))
    entry = data["previous"]
    install = installer or (lambda: install_requirements(root))
    result_path = root / "data/updates/last-result.json"
    try:
        print("Completing the dependency update in the SpaghUI venv...", flush=True)
        install()
        atomic_json(result_path, {"message": "Update completed.", "error": ""})
    except Exception as exc:
        print("Dependency installation failed; restoring the previous version.", flush=True)
        if entry["mode"] == "git":
            if not SHA.fullmatch(entry.get("head", "")):
                raise ValueError("Invalid recovery commit.") from exc
            git = shutil.which("git")
            if not git:
                raise ValueError("Git is required to restore the previous commit.") from exc
            changed = subprocess.run([git, "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
                                     capture_output=True, text=True, timeout=30, check=True)
            if changed.stdout.strip():
                raise ValueError("Local source changes prevent automatic recovery. See data/updates.") from exc
            subprocess.run([git, "-C", str(root), "switch", "--detach", entry["head"]], check=True,
                           env=GIT_ENV, timeout=60)
        else:
            name = entry.get("archive", "")
            if Path(name).name != name or not name.endswith(".zip"):
                raise ValueError("Invalid recovery archive.") from exc
            folder = root / "data/updates/backups"
            archives.apply_archive(root, folder / name, folder / ("failed-" + uuid4().hex + ".zip"))
        try:
            install()
        except Exception as recovery_error:
            raise ValueError("The old code is restored, but its dependencies need repair. "
                             "Activate the venv and run python scripts/update_dependencies.py.") from recovery_error
        atomic_json(result_path, {"message": "The dependency update failed. The previous version was restored.",
                                  "error": redact(str(exc))})
    pending.unlink(missing_ok=True)


class UpdateManager:
    def __init__(self, root, is_busy=lambda: False, install_dependencies=None):
        self.root = Path(root).resolve()
        self.directory = self.root / "data/updates"
        self.is_busy = is_busy
        self.install_dependencies = install_dependencies
        self.lock = threading.RLock()
        self.busy = False
        self.maintenance = False
        self.requests = 0
        self.needs_restart = (self.directory / "pending.json").is_file()
        self.maintenance = self.needs_restart
        self.operation = ""
        self.message = ""
        self.error = ""
        self.lines = deque(maxlen=80)
        self.releases = []
        self.selected_zip = None
        self.checked = False
        self.instance = uuid4().hex
        self.history = []
        try:
            value = json.loads((self.directory / "history.json").read_text(encoding="utf-8"))
            if isinstance(value, list):
                self.history = [i for i in value if isinstance(i, dict) and TAG.fullmatch(i.get("id", ""))][:20]
        except (OSError, ValueError):
            pass
        self.cached = self._local()
        self.running_version = self.cached["version"]
        self.running_signature = self.cached["signature"]
        try:
            result = json.loads((self.directory / "last-result.json").read_text(encoding="utf-8"))
            self.message = result.get("message", "")
            self.error = result.get("error", "")
        except (OSError, ValueError):
            pass

    def _command(self, args, timeout=60):
        result = subprocess.run(args, cwd=self.root, env=GIT_ENV, capture_output=True,
                                text=True, encoding="utf-8", errors="replace", timeout=timeout,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        output = redact((result.stdout or "") + (result.stderr or ""))
        if result.returncode:
            raise ValueError(output.strip()[-6000:] or f"Command failed (exit {result.returncode}).")
        return result.stdout.strip()

    def _git(self, *args, optional=False):
        executable = shutil.which("git")
        if not executable:
            if optional:
                return ""
            raise ValueError("Install Git for Windows to update this Git installation.")
        try:
            return self._command([executable, "-C", str(self.root), *args])
        except (ValueError, subprocess.SubprocessError):
            if optional:
                return ""
            raise

    def _local(self):
        version = read_version(self.root)
        if (self.root / ".git").exists():
            top = self._git("rev-parse", "--show-toplevel", optional=True)
            valid = bool(top) and Path(top).resolve() == self.root
            head = self._git("rev-parse", "HEAD", optional=True) if valid else ""
            branch = self._git("symbolic-ref", "--short", "-q", "HEAD", optional=True) if valid else ""
            remote = self._git("config", "--get", "remote.origin.url", optional=True) if valid else ""
            try:
                dirty = self._git("status", "--porcelain", "--untracked-files=no") if valid else ""
            except (ValueError, subprocess.SubprocessError):
                # If status fails, keep the application usable and block installation.
                dirty = "unknown"
            tag = self._git("describe", "--exact-match", "--tags", "HEAD", optional=True) if head else ""
            return {"mode": "git", "version": version, "revision": head, "branch": branch, "tag": tag,
                    "configured": bool(valid and remote and head), "dirty": bool(dirty),
                    "signature": version + ":" + head + ":" + self._requirements_hash(),
                    "source": "Git / origin", "remoteConfigured": bool(remote)}
        path = self.root / "MANIFEST.sha256"
        development = not path.is_file() and (self.directory / "source.sha256").is_file()
        if development:
            path = self.directory / "source.sha256"
        signature = archives.digest(path.read_bytes()) if path.is_file() else version
        return {"mode": "archive" if path.is_file() else "source", "version": version,
                "revision": "", "branch": "", "tag": "", "dirty": False,
                "configured": path.is_file(), "signature": signature,
                "source": "Development folder" if development else "ZIP installation" if path.is_file() else "Source folder",
                "development": development, "remoteConfigured": False}

    def _requirements_hash(self):
        path = self.root / "requirements.txt"
        return archives.digest(path.read_bytes()) if path.is_file() else ""

    def _default_branch(self):
        symbolic = self._git("symbolic-ref", "--short", "refs/remotes/origin/HEAD", optional=True)
        if symbolic.startswith("origin/"):
            return symbolic[len("origin/"):]
        for name in ("main", "master", self.cached.get("branch")):
            if name and self._git("rev-parse", "--verify", "refs/remotes/origin/" + name, optional=True):
                return name
        raise ValueError("The origin remote has no default branch. Push the initial branch first.")

    def _log(self, message):
        with self.lock:
            self.message = redact(message)
            self.lines.extend(self.message.splitlines()[-30:])

    def status(self):
        with self.lock:
            if not self.busy:
                self.cached = self._local()
                if self.cached["signature"] != self.running_signature:
                    self.needs_restart = True
                    self.maintenance = True
            local = self.cached
            main = next((r for r in self.releases if r["id"] == "latest"), None)
            published = [r for r in self.releases if r["id"] != "latest"]
            newer = any(version_number(r["id"]) > version_number(local["version"]) for r in published)
            return {k: v for k, v in {
                **local, "runningVersion": self.running_version, "instance": self.instance,
                "project": str(self.root), "busy": self.busy, "operation": self.operation,
                "restartRequired": self.needs_restart, "checked": self.checked,
                "pendingDependencies": (self.directory / "pending.json").is_file(),
                "message": self.message, "error": self.error, "log": list(self.lines),
                "versions": [{"id": r["id"], "label": r["label"]} for r in self.releases],
                "localZip": {k: self.selected_zip[k] for k in ("id", "label")} if self.selected_zip else None,
                "backups": [{"id": "backup:" + i["id"], "label": i.get("label", i["id"])} for i in self.history],
                "updateAvailable": bool(main and main.get("ahead")) if local["mode"] == "git" else newer
            }.items() if k != "signature"}

    @contextmanager
    def request_scope(self, path):
        if path.startswith("/api/updates"):
            yield
            return
        with self.lock:
            saving = path in {"/api/workflows", "/api/workflows/manage", "/api/workflows/export", "/api/workflows/export-image"}
            if self.maintenance and not (saving and self.needs_restart and not self.busy):
                raise ValueError("SpaghUI is updating or needs to restart. Open Settings > Updates.")
            self.requests += 1
        try:
            yield
        finally:
            with self.lock:
                self.requests -= 1

    def start(self, action, target=None, expected=None):
        if action not in {"check", "apply"}:
            raise ValueError("Unknown update action.")
        with self.lock:
            if self.busy:
                raise ValueError("An update operation is already running.")
            if action == "apply":
                if self.needs_restart:
                    raise ValueError("Restart SpaghUI before another update.")
                if self.requests or self.is_busy():
                    raise ValueError("Finish the current requests and queued jobs before updating.")
                self.cached = self._local()
                if not self.cached["configured"]:
                    raise ValueError("Connect this folder to its Git origin, or install a release ZIP.")
                if expected and expected != (self.cached["revision"] or self.cached["version"]):
                    raise ValueError("The installed version changed. Check for updates again.")
                self.maintenance = True
            self.busy = True
            self.operation = action
            self.error = ""
            self.lines.clear()
            threading.Thread(target=self._worker, args=(action, target), daemon=True, name="SpaghUI update").start()
        return self.status()

    def _worker(self, action, target):
        try:
            if action == "check":
                self._check()
            else:
                self._apply(target)
        except Exception as exc:
            with self.lock:
                self.error = redact(str(exc))
                self.message = "Update failed. " + self.error
                self.lines.append(self.message)
        finally:
            with self.lock:
                self.busy = False
                self.maintenance = self.needs_restart
                self.cached = self._local()

    def _check(self):
        local = self._local()
        self.releases = []
        self.checked = False
        versions, warnings = [], []
        tags = {}
        if local["mode"] == "git":
            if not local["configured"]:
                raise ValueError("This Git folder needs an origin remote and an initial commit.")
            self._log("Fetching origin and version tags…")
            self._git("fetch", "--tags", "origin")
            branch = self._default_branch()
            revision = self._git("rev-parse", "refs/remotes/origin/" + branch)
            tags = {tag.lstrip("v"): tag for tag in self._git("tag", "--list", "--sort=-version:refname").splitlines()
                    if version_number(tag)[3]}
        else:
            branch = "main"
            revision = ""
            try:
                revision = repository_head()
            except (OSError, ValueError) as exc:
                warnings.append("Main unavailable: " + str(exc))
        if revision:
            versions.append({"id": "latest", "label": f"{branch} · {revision[:8]}",
                             "latestRevision": revision, "branch": branch})
        self._log("Checking published GitHub releases…")
        try:
            published = release_listing()
        except (OSError, ValueError) as exc:
            published = []
            warnings.append("Releases unavailable: " + str(exc))
        for item in published:
            if local["mode"] == "git":
                tag = tags.get(item["id"].lstrip("v"))
                if not tag:
                    continue
                item["revision"] = self._git("rev-parse", "refs/tags/" + tag + "^{commit}")
            versions.append(item)
        self.releases = versions
        self.checked = True
        if not versions:
            raise ValueError(" ".join(warnings) or "No versions available.")
        message = "Versions are ready."
        if local["mode"] == "git":
            head = local["revision"]
            if revision == head:
                message = f"Already on the latest commit of {branch}."
            elif self._git("merge-base", head, revision, optional=True) == revision:
                message = f"Local commits are ahead of {branch}."
            else:
                versions[0]["ahead"] = True
                message = f"{branch} is available at {revision[:8]}."
        self._log(" ".join([message, *warnings]))

    def select_zip(self, selected):
        if not selected:
            return self.status()
        path = Path(selected)
        if path.suffix.lower() != ".zip" or not path.is_file():
            raise ValueError("Choose a SpaghUI release ZIP.")
        if path.stat().st_size > archives.MAX_ARCHIVE:
            raise ValueError("Release ZIP exceeds 128 MiB.")
        checksum = archives.digest(path.read_bytes())
        files, _ = archives.read_archive(path)
        version = release_version(files)
        with self.lock:
            if self.busy or self.needs_restart:
                raise ValueError("Finish the current operation before choosing a ZIP.")
            self.selected_zip = {"id": "zip:" + uuid4().hex, "path": path, "version": version,
                                 "label": f"{version} · {path.name}", "digest": checksum}
            self.error = ""
            self._log("ZIP contents checked. Only install archives you trust.")
        return self.status()

    def _zip_tag(self, path, version):
        # A Git checkout must remain a clean checkout even when downgrading offline.
        import zipfile
        files, _ = archives.read_archive(path)
        files.pop("MANIFEST.sha256")
        for tag in (version, "v" + version):
            commit = self._git("rev-parse", "--verify", "refs/tags/" + tag + "^{commit}", optional=True)
            if not SHA.fullmatch(commit):
                continue
            with tempfile.TemporaryDirectory(dir=self.directory) as tmp:
                snapshot = Path(tmp) / "tracked.zip"
                self._git("archive", "--format=zip", "--output=" + str(snapshot), commit)
                with zipfile.ZipFile(snapshot) as zip_file:
                    names = {i.filename for i in zip_file.infolist() if not i.is_dir()} - {"MANIFEST.sha256"}
                    if names == files.keys() and all(same_source(files[n], zip_file.read(n)) for n in names):
                        return commit
        raise ValueError("ZIP does not match an available local release tag. Check for updates to fetch tags, "
                         "or extract this ZIP in a separate folder.")

    def _save_history(self, entry):
        with self.lock:
            self.history = [entry, *self.history][:20]
            atomic_json(self.directory / "history.json", self.history)

    def _apply(self, target):
        if not isinstance(target, str):
            raise ValueError("Choose a version.")
        local = self._local()
        if not local["configured"]:
            raise ValueError("This installation has no Git origin or managed file manifest.")
        if local["mode"] == "git" and local["dirty"]:
            raise ValueError("Local tracked files have changes. Commit or save them before updating. Untracked files are kept.")
        backup = None
        selected = self.selected_zip if target.startswith("zip:") else None
        if target.startswith("zip:"):
            if not selected or selected["id"] != target:
                raise ValueError("Select the release ZIP again.")
            release = dict(selected)
        elif target.startswith("backup:"):
            backup = next((i for i in self.history if "backup:" + i["id"] == target), None)
            if backup is None or backup.get("mode") != local["mode"]:
                raise ValueError("The selected backup is unavailable for this installation.")
            release = backup
        else:
            # Install exactly the revision or release the user saw during Check.
            release = next((i for i in self.releases if i["id"] == target), None)
        if release is None:
            raise ValueError("The selected version is no longer available.")
        self.directory.mkdir(parents=True, exist_ok=True)
        identifier = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:8]
        entry = {"id": identifier, "mode": local["mode"], "version": local["version"],
                 "label": local["version"] + " · " + datetime.now().strftime("%Y-%m-%d %H:%M")}
        before_requirements = self._requirements_hash()
        changed = False
        dependencies_started = False
        restore = None
        try:
            if local["mode"] == "git":
                old_head = local["revision"]
                entry.update(head=old_head, branch=local["branch"])
                def restore_git():
                    self._git("switch", "--detach", old_head)
                restore = restore_git
                if selected:
                    if (selected["path"].stat().st_size > archives.MAX_ARCHIVE or
                            archives.digest(selected["path"].read_bytes()) != selected["digest"]):
                        raise ValueError("The ZIP changed. Select it again.")
                    destination = self._zip_tag(selected["path"], selected["version"])
                elif backup:
                    destination = backup.get("head", "")
                elif target == "latest":
                    destination = release["latestRevision"]
                else:
                    destination = release["revision"]
                if not SHA.fullmatch(destination):
                    raise ValueError("Invalid target commit.")
                self._log("Installing " + (release.get("label") or target) + "...")
                if target == "latest" and not backup:
                    branch = release["branch"]
                    if self._git("show-ref", "--verify", "refs/heads/" + branch, optional=True):
                        self._git("switch", branch)
                    else:
                        self._git("switch", "--track", "-c", branch, "origin/" + branch)
                    changed = self._git("rev-parse", "HEAD") != old_head
                    if self._git("merge-base", "HEAD", destination) != self._git("rev-parse", "HEAD"):
                        raise ValueError("Local commits are ahead or have diverged. Review them in Git first.")
                    self._git("merge", "--ff-only", destination)
                else:
                    self._git("switch", "--detach", destination)
                changed = True
            else:
                folder = self.directory / "backups"
                folder.mkdir(parents=True, exist_ok=True)
                previous = folder / (identifier + ".zip")
                entry["archive"] = previous.name
                context = None
                if backup:
                    name = backup.get("archive", "")
                    if Path(name).name != name or not name.endswith(".zip"):
                        raise ValueError("Invalid backup archive.")
                    downloaded = folder / name
                    if not downloaded.is_file():
                        raise ValueError("The backup archive is missing.")
                def restore_zip():
                    restore_backup = folder / (identifier + "-failed.zip")
                    archives.apply_archive(self.root, previous, restore_backup)
                restore = restore_zip
                try:
                    if not backup:
                        context = tempfile.TemporaryDirectory(prefix="download-", dir=self.directory)
                        downloaded = Path(context.name) / "release.zip"
                        if selected:
                            if selected["path"].stat().st_size > archives.MAX_ARCHIVE:
                                raise ValueError("The ZIP changed. Select it again.")
                            shutil.copyfile(selected["path"], downloaded)
                            if downloaded.stat().st_size > archives.MAX_ARCHIVE or archives.digest(downloaded.read_bytes()) != selected["digest"]:
                                raise ValueError("The ZIP changed. Select it again.")
                        elif target == "latest":
                            revision = release["latestRevision"]
                            if not SHA.fullmatch(revision):
                                raise ValueError("Invalid source revision.")
                            source = downloaded.with_name("source.zip")
                            self._log("Downloading main at " + revision[:8] + "…")
                            download_release({"url": f"https://codeload.github.com/{REPOSITORY}/zip/{revision}"}, source)
                            archives.write_archive(downloaded, archives.unpack(source, repository=True))
                        else:
                            self._log("Downloading " + release["label"] + "…")
                            download_release(release, downloaded)
                            if release_version(archives.read_archive(downloaded)[0]) != target.lstrip("v"):
                                raise ValueError("Release tag and ZIP version disagree.")
                    preserved = archives.apply_archive(self.root, downloaded, previous)
                    changed = True
                    self._log(f"Application files installed; {preserved} existing workflows kept.")
                finally:
                    if context is not None:
                        context.cleanup()
            if before_requirements != self._requirements_hash():
                if self.install_dependencies is not None:
                    dependencies_started = True
                    self.install_dependencies()
                else:
                    atomic_json(self.directory / "pending.json", {"previous": entry})
            self._save_history(entry)
            self.needs_restart = True
            self._log("Version installed. Restart SpaghUI to complete dependencies and load it." if
                      (self.directory / "pending.json").is_file() else "Version installed. Restart SpaghUI to use it.")
        except Exception:
            if changed and restore:
                self._log("Restoring the previous application files...")
                restore()
                (self.directory / "pending.json").unlink(missing_ok=True)
                # pip may have replaced some packages before failing.
                self.needs_restart = True
                if dependencies_started:
                    try:
                        self.install_dependencies()
                    except Exception as rollback_error:
                        self._log("Previous dependency installation needs attention: " + str(rollback_error))
            raise

    def prepare_restart(self, operation="restart"):
        with self.lock:
            if self.busy or self.requests or self.is_busy():
                raise ValueError("Finish current requests and queued jobs before restarting or stopping.")
            self.maintenance = True
            self.busy = True
            self.operation = operation
            self._log("Stopping SpaghUI..." if operation == "stop" else "Restarting SpaghUI...")

def restart_application(http, root, *, normal_mode=False):
    """The helper waits for this server's port to close before starting the new code."""
    from .launcher import CONSOLE_SUPERVISED, CONSOLE_RESTART, CONSOLE_RESTART_NORMAL
    if os.environ.get(CONSOLE_SUPERVISED) == "1":
        http.console_restart_code = CONSOLE_RESTART_NORMAL if normal_mode else CONSOLE_RESTART
        def stop_for_console():
            time.sleep(.3)
            http.shutdown()
        threading.Thread(target=stop_for_console, daemon=True).start()
        return
    port = http.server_port
    arguments = [sys.executable, "-X", "utf8", "-X", "faulthandler", "-B", "-u",
                 str(root / "app.py"), "--no-browser", "--port", str(port)]
    code = (
        "import socket,time,subprocess,os,ctypes\n"
        "if os.name=='nt':\n"
        " from ctypes import wintypes\n"
        " kernel=ctypes.WinDLL('kernel32',use_last_error=True)\n"
        " kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD];kernel.OpenProcess.restype=wintypes.HANDLE\n"
        " kernel.WaitForSingleObject.argtypes=[wintypes.HANDLE,wintypes.DWORD];kernel.WaitForSingleObject.restype=wintypes.DWORD\n"
        " kernel.CloseHandle.argtypes=[wintypes.HANDLE]\n"
        f" handle=kernel.OpenProcess(0x00100000,False,{os.getpid()})\n"
        " if handle:\n"
        "  outcome=kernel.WaitForSingleObject(handle,60000);kernel.CloseHandle(handle)\n"
        "  if outcome!=0:raise SystemExit('The old server did not exit.')\n"
        f"address=('127.0.0.1',{port})\n"
        "for attempt in range(150):\n"
        " try:\n"
        "  connection=socket.create_connection(address,timeout=.2);connection.close()\n"
        " except OSError:break\n"
        " time.sleep(.2)\n"
        "else:raise SystemExit('The old server did not release its port.')\n"
        f"subprocess.Popen({arguments!r},cwd={str(root)!r},creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))\n"
    )
    logs = root / "data/logs"
    logs.mkdir(parents=True, exist_ok=True)
    with (logs / "restart.log").open("ab") as output:
        environment = os.environ.copy()
        if normal_mode:
            environment.pop("SPAGHUI_SAFE_MODE", None)
        subprocess.Popen([sys.executable, "-c", code], cwd=root, stdout=output, stderr=output, env=environment,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    def stop():
        time.sleep(.3)
        http.shutdown()
    threading.Thread(target=stop, daemon=True).start()
