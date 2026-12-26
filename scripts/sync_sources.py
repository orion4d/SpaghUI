"""Compare a SpaghUI development install with a separate Git checkout."""
import argparse
from dataclasses import dataclass
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from spaghui_app.update_archive import destination, managed_name


def git(repo, *args):
    return subprocess.check_output(["git", "--no-optional-locks", "-C", str(repo), *args])


def public_source(name):
    """Only tracked application files. A tracked preset can still be personal."""
    try:
        managed_name(name)
    except ValueError:
        return False
    path = Path(name.casefold())
    if any(part in {"workflow", "lists", "site", "presets", "_perso", "dist", "build"}
           or part.startswith(("presets_", ".env")) for part in path.parts):
        return False
    if len(path.parts) == 1:
        return name != "MANIFEST.sha256"
    if path.suffix in {".ttf", ".gz"}:
        return name in {"nodes/sam31/clip.bpe.gz", "nodes/sdxl/assets/bpe_simple_vocab_16e6.txt.gz",
                        "spaghui_app/diffusion/fibo2/fonts/DejaVuSans-subset.ttf"}
    return path.name in {"license", "license-moss", ".gitignore", ".gitkeep"} or path.suffix in {
        ".py", ".js", ".css", ".html", ".json", ".md", ".txt", ".jinja", ".rs",
        ".sh", ".bat", ".ps1", ".yml", ".yaml", ".svg",
    }


def fingerprint(raw):
    # Ignore checkout line endings, but compare binary assets byte for byte.
    if b"\0" not in raw:
        raw = raw.replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def local_folder(dev):
    folder = dev / "000-dev" / "sync-sources"
    for path in (folder.parent, folder, folder / "base.json"):
        if path.is_symlink() or path.is_junction():
            raise ValueError(f"Linked state path: {path}")
    return folder


@dataclass
class Plan:
    repo: Path
    dev: Path
    direction: str
    head: str
    common: dict
    changes: dict
    conflicts: dict
    retired: list

    def token(self):
        details = json.dumps(vars(self), default=str, sort_keys=True).encode()
        return hashlib.sha256(details).hexdigest()[:16]

    def report(self):
        print(f"{self.direction} at {self.head[:10]} | {self.repo} | {self.dev}")
        for name in self.retired:
            print(f"NO LONGER TRACKED (left in place)  {name}")
        for name in self.changes:
            print(f"COPY  {name}")
        for name, reason in self.conflicts.items():
            print(f"CONFLICT  {name}  ({reason})")
        print(f"{len(self.common)} identical, {len(self.changes)} to copy, "
              f"{len(self.conflicts)} conflicts. Personal files excluded.")


def compare(repo, dev, direction):
    repo, dev = repo.resolve(strict=True), dev.resolve(strict=True)
    if direction not in ("from-git", "to-git"):
        raise ValueError("Choose from-git or to-git.")
    if dev.is_relative_to(repo) or repo.is_relative_to(dev) or (dev / ".git").exists():
        raise ValueError("Use separate directories and a non-Git development install.")
    for root in repo, dev:
        for marker in ("app.py", "VERSION", "spaghui_app/server.py"):
            if not destination(root, marker).is_file():
                raise ValueError(f"Not a SpaghUI installation: {root}")
    if Path(git(repo, "rev-parse", "--show-toplevel").decode().strip()).resolve() != repo:
        raise ValueError("Select the root of the Git checkout.")
    head = git(repo, "rev-parse", "HEAD").decode().strip()
    if git(repo, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Tracked Git files have local changes. Review them before syncing.")

    state = local_folder(dev) / "base.json"
    previous = {}
    if state.exists():
        saved = json.loads(state.read_text("utf-8"))
        if not isinstance(saved, dict) or saved.get("repo") != str(repo) or not isinstance(saved.get("files"), dict):
            raise ValueError("Invalid baseline or different checkout.")
        previous = saved["files"]

    plan = Plan(repo, dev, direction, head, {}, {}, {}, [])
    tracked = set()
    folded = set()
    for entry in git(repo, "ls-tree", "-r", "-z", head).split(b"\0"):
        if not entry:
            continue
        meta, raw_name = entry.split(b"\t", 1)
        name = raw_name.decode("utf-8")
        if not public_source(name):
            continue
        if not meta.startswith((b"100644 ", b"100755 ")):
            raise ValueError(f"Unsupported Git entry: {name}")
        if name.casefold() in folded:
            raise ValueError(f"Ambiguous filename on Windows: {name}")
        folded.add(name.casefold())
        tracked.add(name)
        git_file, dev_file = destination(repo, name), destination(dev, name)
        published = fingerprint(git_file.read_bytes())
        local = fingerprint(dev_file.read_bytes()) if dev_file.exists() else None
        before = previous.get(name)
        if published == local:
            plan.common[name] = published
        elif direction == "from-git" and local == before:
            plan.changes[name] = (published, local)
        elif direction == "to-git" and published == before and local is not None:
            plan.changes[name] = (local, published)
        elif before is None:
            plan.conflicts[name] = "no shared baseline"
        elif local is None:
            plan.conflicts[name] = "missing development file"
        elif before not in (published, local):
            plan.conflicts[name] = "both copies changed"
        else:
            plan.conflicts[name] = "destination changed"
    plan.retired = sorted(name for name in previous.keys() - tracked if public_source(name))
    return plan


def atomic_write(path, data, mode_from=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            stream.write(data)
        if mode_from:
            shutil.copymode(mode_from, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def apply(plan, token):
    if plan.conflicts or token != plan.token():
        raise ValueError("Conflict or expired preview. Review both copies again.")
    repo, dev = plan.repo, plan.dev
    source, target = (repo, dev) if plan.direction == "from-git" else (dev, repo)
    folder = local_folder(dev)
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder / "sync.lock"
    with lock.open("x"):
        pass
    try:
        if git(repo, "rev-parse", "HEAD").decode().strip() != plan.head:
            raise ValueError("Git revision changed. Review again.")
        if plan.changes:
            copy_changes(plan, source, target, folder)
        else:
            save_baseline(plan, folder)
    finally:
        lock.unlink()


def save_baseline(plan, folder):
    files = {**plan.common, **{name: new for name, (new, _) in plan.changes.items()}}
    state = {"repo": str(plan.repo), "files": files}
    atomic_write(folder / "base.json", json.dumps(state, sort_keys=True, indent=2).encode())


def copy_changes(plan, source, target, folder):
    backup = Path(tempfile.mkdtemp(prefix="backup-", dir=folder))
    print(f"Backup: {backup}")
    record = {"target": str(target), "head": plan.head, "files": plan.changes}
    (backup / "changes.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    originals = backup / "originals"
    written = []
    try:
        for name, (new, old) in plan.changes.items():
            src, dst = destination(source, name), destination(target, name)
            raw = src.read_bytes()
            current = fingerprint(dst.read_bytes()) if dst.exists() else None
            if current != old or fingerprint(raw) != new:
                raise ValueError(f"File changed during sync: {name}")
            if old is not None:
                saved = originals / name
                saved.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(dst, saved)
                if saved.read_bytes() != dst.read_bytes() or fingerprint(saved.read_bytes()) != old:
                    raise ValueError(f"Backup verification failed: {name}")
            atomic_write(dst, raw, dst if old is not None else src)
            written.append(name)
            if dst.read_bytes() != raw:
                raise ValueError(f"Copy verification failed: {name}")
        save_baseline(plan, folder)
    except (Exception, KeyboardInterrupt) as exc:
        failed = []
        for name in reversed(written):
            try:
                dst = destination(target, name)
                new, old = plan.changes[name]
                if fingerprint(dst.read_bytes()) != new:
                    failed.append(name)
                elif old is None:
                    dst.unlink()  # Only undo a file created by this invocation.
                else:
                    saved = originals / name
                    atomic_write(dst, saved.read_bytes(), saved)
            except (OSError, ValueError):
                failed.append(name)
        if failed:
            raise ValueError(f"Manual recovery needed for {failed}. Backup: {backup}") from exc
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("direction", choices=("from-git", "to-git"))
    parser.add_argument("--apply", metavar="TOKEN", help="Apply a previously reviewed preview")
    parser.add_argument("--dev", type=Path, required=True, help="Local development installation")
    parser.add_argument("--repo", type=Path, default=ROOT, help="Git checkout (default: script root)")
    args = parser.parse_args()
    try:
        plan = compare(args.repo, args.dev, args.direction)
        plan.report()
        if plan.conflicts:
            return 1
        if args.apply:
            apply(plan, args.apply)
            print("Baseline saved. No Git commit or push performed.")
        else:
            print(f"Preview only. To confirm, repeat with --apply {plan.token()}")
        return 0
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"Sync stopped: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
