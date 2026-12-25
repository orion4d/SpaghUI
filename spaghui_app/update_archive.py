"""Validated, reversible application-file updates. User directories are never managed."""
import hashlib
from pathlib import PurePosixPath
import re
import zipfile

ROOT_FILES = {"app.py", "VERSION", "requirements.txt", "README.md", "INSTALLATION.md", "LICENSE",
              "THIRD_PARTY_NOTICES.md", ".gitignore", ".gitattributes", "installer_windows.bat",
              "lancer_windows.bat", "venv-activate.bat", "MANIFEST.sha256"}
ROOT_DIRS = {"spaghui_app", "nodes", "scripts", "docs", "licenses", "workflow", "lists", ".github"}
PRIVATE_PARTS = {".git", ".venv", "venv", "models", "data", "cache", "tmp", "000-dev", "__pycache__"}
PRIVATE_PREFIXES = ("lists/_perso/", "workflow/_perso/",
                    "nodes/orion4d_textmakerpro/rendered_images/", "nodes/orion4d_textmakerpro/text_creations/",
                    "nodes/orion4d_metaprompt/vision_inputs/", "nodes/orion4d_metaprompt/vision_presets/",
                    "nodes/orion4d_metaprompt/ollama_presets/", "nodes/orion4d_layer_manager/presets_gradients/",
                    "nodes/orion4d_layer_manager/presets_shadows/")
MAX_ARCHIVE = 128 * 1024 * 1024
MAX_EXPANDED = 256 * 1024 * 1024

def digest(data):
    return hashlib.sha256(data).hexdigest()

def managed_name(name):
    if not isinstance(name, str) or "\\" in name or ":" in name or "\x00" in name:
        raise ValueError("Invalid archive path.")
    path = PurePosixPath(name)
    if name != path.as_posix() or any(p.endswith((".", " ")) or re.search(r'[<>"|?*\x00-\x1f]', p)
                                          or re.fullmatch(r"(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\..*)?", p, re.I) for p in path.parts):
        raise ValueError("Invalid application filename.")
    if path.is_absolute() or any(p in {"", ".", ".."} or p.casefold() in PRIVATE_PARTS for p in path.parts):
        raise ValueError("An archive cannot contain private directories or parent paths.")
    if not path.parts or (len(path.parts) == 1 and name not in ROOT_FILES) or (len(path.parts) > 1 and path.parts[0] not in ROOT_DIRS):
        raise ValueError("An archive contains a file outside the application.")
    if name.casefold().startswith(PRIVATE_PREFIXES) or path.suffix.lower() in {".safetensors", ".pth", ".pt", ".ckpt", ".engine", ".exe", ".dll", ".pyc"}:
        raise ValueError("An archive contains runtime files or model weights.")
    return name

def destination(root, name):
    managed_name(name)
    root = root.resolve()
    target = root.joinpath(*PurePosixPath(name).parts)
    if not target.resolve().is_relative_to(root):
        raise ValueError("An application path points outside the installation.")
    for part in (target, *target.parents):
        if part == root:
            break
        if part.is_symlink() or part.is_junction():
            raise ValueError("Linked application paths cannot be updated.")
    return target

def manifest(raw):
    result = {}
    for line in raw.decode("utf-8").splitlines():
        if not line:
            continue
        parts = line.split("  ", 1)
        if len(parts) != 2 or not re.fullmatch(r"[a-f0-9]{64}", parts[0]):
            raise ValueError("Invalid release manifest.")
        checksum, name = parts
        managed_name(name)
        if name == "MANIFEST.sha256" or name in result:
            raise ValueError("Duplicate or self-referencing manifest entry.")
        result[name] = checksum
    if not result:
        raise ValueError("Empty release manifest.")
    return result

def unpack(path, *, repository=False):
    if path.stat().st_size > MAX_ARCHIVE:
        raise ValueError("Release ZIP exceeds 128 MiB.")
    with zipfile.ZipFile(path) as archive:
        infos = [i for i in archive.infolist() if not i.is_dir()]
        if len(infos) > 6000 or sum(i.file_size for i in infos) > MAX_EXPANDED:
            raise ValueError("Release ZIP exceeds the application size limit.")
        names = [i.filename for i in infos]
        prefix = "" if "MANIFEST.sha256" in names else names[0].split("/")[0] + "/" if names else ""
        if prefix and prefix[:-1] in ("", ".", ".."):
            raise ValueError("Invalid release ZIP root.")
        files, seen = {}, set()
        for info in infos:
            if prefix and not info.filename.startswith(prefix):
                raise ValueError("Release ZIP must have one application root.")
            name = info.filename[len(prefix):]
            managed_name(name)
            if name.casefold() in seen or (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("Duplicate or linked release file.")
            seen.add(name.casefold())
            files[name] = archive.read(info)
        for required in ("app.py", "VERSION", "requirements.txt", "spaghui_app/launcher.py", "spaghui_app/server.py"):
            if required not in files:
                raise ValueError(f"Required application file missing: {required}")
        if repository:
            # Only the updater's pinned GitHub source download can use this path.
            # Older commits may contain a stale release manifest.
            files.pop("MANIFEST.sha256", None)
            return files
        if "MANIFEST.sha256" not in files:
            raise ValueError("Use the SpaghUI release ZIP, which includes MANIFEST.sha256.")
        checksums = manifest(files["MANIFEST.sha256"])
        if set(files) - {"MANIFEST.sha256"} != set(checksums):
            raise ValueError("The ZIP contents do not match its manifest.")
        for name, checksum in checksums.items():
            if digest(files[name]) != checksum:
                raise ValueError(f"Release checksum mismatch: {name}")
        return files, checksums


def read_archive(path):
    try:
        return unpack(path)
    except (zipfile.BadZipFile, RuntimeError, OSError) as exc:
        raise ValueError("Cannot read the SpaghUI release ZIP.") from exc

def write_archive(path, files):
    checksums = {name: digest(raw) for name, raw in files.items() if name != "MANIFEST.sha256"}
    raw_manifest = "".join(f"{value}  {name}\n" for name, value in sorted(checksums.items())).encode()
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, raw in files.items():
            if name != "MANIFEST.sha256":
                archive.writestr("SpaghUI/" + name, raw)
        archive.writestr("SpaghUI/MANIFEST.sha256", raw_manifest)

def apply_archive(root, archive_path, backup_path):
    files, incoming = read_archive(archive_path)
    old_manifest = root / "MANIFEST.sha256"
    if not old_manifest.is_file():
        old_manifest = root / "data/updates/source.sha256"
    if not old_manifest.is_file():
        raise ValueError("This source folder has no release manifest. Use Git, or install a release ZIP.")
    previous = manifest(old_manifest.read_bytes())
    # Existing workflows are user documents, even when they started as examples.
    changes = {name: raw for name, raw in files.items()
               if not name.startswith("workflow/") or not destination(root, name).exists()}
    removals = {name for name in previous.keys() - incoming.keys() if not name.startswith("workflow/")}
    for name in set(changes) | removals:
        if name == "MANIFEST.sha256":
            continue
        target = destination(root, name)
        if target.exists():
            if not target.is_file():
                raise ValueError(f"An application file is obstructed: {name}")
            actual = digest(target.read_bytes())
            expected = previous.get(name)
            if expected is not None and actual != expected:
                raise ValueError(f"Local application changes would be overwritten: {name}")
            if expected is None and actual != incoming.get(name):
                raise ValueError(f"A local file conflicts with this release: {name}")
    snapshot = {name: destination(root, name).read_bytes() for name in previous
                if not name.startswith("workflow/") and destination(root, name).is_file()}
    snapshot["MANIFEST.sha256"] = old_manifest.read_bytes()
    write_archive(backup_path, snapshot)
    originals = {name: destination(root, name).read_bytes() if destination(root, name).is_file() else None
                 for name in set(changes) | removals}
    def put(name, raw):
        target = destination(root, name)
        if raw is None:
            target.unlink(missing_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + ".update-tmp")
            try:
                temporary.write_bytes(raw)
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
    try:
        for name, raw in changes.items():
            put(name, raw)
        for name in removals:
            put(name, None)
    except Exception:
        for name, raw in originals.items():
            put(name, raw)
        raise
    return sum(name.startswith("workflow/") and name not in changes for name in files)
