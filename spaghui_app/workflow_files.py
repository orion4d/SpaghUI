"""Write named workflow JSON files into the project directory."""

import hashlib
import json
import re
import threading
import unicodedata
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4


LOCK = threading.RLock()
UNSAFE = re.compile(r'[<>:"/\\|?*\x00-\x1f\x7f]')
RESERVED = re.compile(r"(?:CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])(?:\..*)?", re.I)


class NameConflict(Exception):
    def __init__(self, name, version):
        self.name = name
        self.version = version


def entry_name(name, *, workflow=False):
    if not isinstance(name, str):
        raise ValueError("Enter a workflow name.")
    name = unicodedata.normalize("NFC", name.strip())
    if workflow and name.lower().endswith(".json"):
        name = name[:-5].rstrip()
    if not 1 <= len(name) <= 120 or name.endswith(".") or UNSAFE.search(name) or RESERVED.fullmatch(name):
        raise ValueError("Choose a valid filename of 1 to 120 characters.")
    return name


def workflow_name(name):
    return entry_name(name, workflow=True)


def folder_path(root, folder):
    if not isinstance(folder, str) or len(folder) > 1000:
        raise ValueError("Invalid workflow folder.")
    if root.resolve() != root.parent.resolve() / root.name:
        raise ValueError("The workflow directory cannot be a link.")
    current = root
    for part in folder.split("/") if folder else ():
        if entry_name(part) != part:
            raise ValueError("Invalid workflow folder.")
        current /= part
        if current.is_symlink() or current.is_junction() or not current.is_dir():
            raise FileNotFoundError("Workflow folder not found.")
    return current


def browse(root, folder):
    with LOCK:
        directory = folder_path(root, folder)
        folders = sorted((path.name for path in directory.iterdir()
                          if path.is_dir() and not path.is_symlink() and not path.is_junction()),
                         key=str.casefold) if directory.is_dir() else []
        return {"folder": folder, "folders": folders, "workflows": list_workflows(directory)}


def workflow_file(directory, name):
    # A listed filename can itself end in .json before the final extension.
    if entry_name(name) != name:
        raise ValueError("Invalid workflow name.")
    path = directory / f"{name}.json"
    if path.is_symlink() or path.resolve().parent != directory.resolve() or not path.is_file():
        raise FileNotFoundError(name)
    return path


def list_workflows(directory):
    if not directory.is_dir():
        return []
    with LOCK:
        return sorted((file.stem for file in directory.iterdir() if file.suffix.lower() == ".json"
                       and not file.is_symlink() and file.is_file()), key=str.casefold)


def read(directory, name):
    with LOCK:
        path = workflow_file(directory, name)
        with path.open("rb") as source:
            data = source.read(512 * 1024 + 1)
    if len(data) > 512 * 1024:
        raise ValueError("The workflow file exceeds 512 KB.")
    workflow = json.loads(data)
    return {"name": path.stem, "workflow": workflow, "version": hashlib.sha256(data).hexdigest()}


def save(directory, name, workflow, expected=None):
    name = workflow_name(name)
    data = (json.dumps(workflow, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    if len(data) > 512 * 1024:
        raise ValueError("The workflow file exceeds 512 KB.")
    with LOCK:
        directory.mkdir(parents=True, exist_ok=True)
        if directory.resolve() != directory.parent.resolve() / directory.name:
            raise ValueError("The workflow directory must be at the root of the project.")
        target = directory / f"{name}.json"
        if target.is_symlink():
            raise ValueError("The destination file is a symbolic link.")
        if target.exists():
            with target.open("rb") as existing:
                version = hashlib.file_digest(existing, "sha256").hexdigest()
            if expected != version:
                raise NameConflict(name, version)
        temporary = None
        try:
            with NamedTemporaryFile(dir=directory, delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(data)
            temporary.replace(target)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    return {"name": name, "path": f"workflow/{target.name}", "version": hashlib.sha256(data).hexdigest()}


def save_in(root, folder, name, workflow, expected=None):
    with LOCK:
        result = save(folder_path(root, folder), name, workflow, expected)
    return {**result, "folder": folder, "path": "/".join(filter(None, ("workflow", folder, result["name"] + ".json")))}


def manage(root, request, *, sanitize=None):
    action, folder = request.get("action"), request.get("folder", "")
    with LOCK:
        directory = folder_path(root, folder)
        if action == "create-folder":
            name = entry_name(request.get("name"))
            directory.mkdir(parents=True, exist_ok=True)
            (directory / name).mkdir()
            return {"name": name}
        if action == "delete-folder":
            name = entry_name(request.get("name"))
            target = folder_path(root, "/".join(filter(None, (folder, name))))
            if not target.resolve().is_relative_to(root.resolve()) or target == root:
                raise ValueError("Invalid workflow folder.")
            entries = list(target.rglob("*"))
            for path in entries:
                if path.is_symlink() or path.is_junction() or not path.resolve().is_relative_to(target.resolve()):
                    raise ValueError("The folder contains a link. Remove the link before deleting the folder.")
            for path in sorted(entries, key=lambda path: len(path.parts), reverse=True):
                path.rmdir() if path.is_dir() else path.unlink()
            target.rmdir()
            return {"name": name}
        source = workflow_file(directory, request.get("name"))
        if action == "delete":
            source.unlink()
            return {"name": source.stem}
        if action == "move":
            destination = request.get("destination")
            target = folder_path(root, destination) / source.name
            if target.parent.resolve() != directory.resolve():
                if target.exists() or target.is_symlink():
                    raise FileExistsError("A workflow already has that name.")
                source.rename(target)
            return {"name": source.stem, "folder": destination,
                    "path": "/".join(filter(None, ("workflow", destination, source.name)))}
        name = workflow_name(request.get("newName"))
        if action == "rename":
            target = directory / f"{name}.json"
            if target.is_symlink() or (target.exists() and not source.samefile(target)):
                raise FileExistsError("A workflow already has that name.")
            source.rename(target)
            return {"name": name, "folder": folder,
                    "path": "/".join(filter(None, ("workflow", folder, target.name)))}
        if action == "copy":
            workflow = read(directory, source.stem)["workflow"]
            workflow["cacheId"] = uuid4().hex
            if sanitize is not None:
                workflow = sanitize(workflow)
            return save_in(root, folder, name, workflow)
        raise ValueError("Unknown workflow action.")
