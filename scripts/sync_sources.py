"""Compare a SpaghUI development install with a separate Git checkout."""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from spaghui_app.update_archive import destination, managed_name


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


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
    return path.name in {"license", ".gitignore", ".gitkeep"} or path.suffix in {
        ".py", ".js", ".css", ".html", ".json", ".md", ".txt", ".jinja", ".rs",
        ".sh", ".bat", ".ps1", ".yml", ".yaml", ".ttf", ".gz",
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
    for entry in git(repo, "ls-tree", "-r", "-z", head).split(b"\0"):
        if not entry:
            continue
        meta, raw_name = entry.split(b"\t", 1)
        name = raw_name.decode("utf-8")
        if not public_source(name):
            continue
        if not meta.startswith((b"100644 ", b"100755 ")):
            raise ValueError(f"Unsupported Git entry: {name}")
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("direction", choices=("from-git", "to-git"))
    parser.add_argument("--dev", type=Path, required=True, help="Local development installation")
    parser.add_argument("--repo", type=Path, default=ROOT, help="Git checkout (default: script root)")
    args = parser.parse_args()
    try:
        plan = compare(args.repo, args.dev, args.direction)
        plan.report()
        return 1 if plan.conflicts else 0
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"Sync stopped: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
