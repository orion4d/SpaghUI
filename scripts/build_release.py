"""Build the versioned release ZIP from committed Git source files."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import zipfile

SCRIPT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_ROOT))
from spaghui_app.update_archive import managed_name, read_archive

# Only these bundled tokenizer tables and font may bypass text decoding.
BINARY_ASSETS = {
    "nodes/sam31/clip.bpe.gz":
        "f1beb48fc78c990df6e28cb11b56e8d71ec792d8217cd916ab68e0d95768961b",
    "nodes/sdxl/assets/bpe_simple_vocab_16e6.txt.gz":
        "924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a",
    "spaghui_app/diffusion/fibo2/fonts/DejaVuSans-subset.ttf":
        "9588b91d23d79f29cbc144a186f43c6adbe78e565afef770698f4fdbc98e4dd8",
}

def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], stderr=subprocess.STDOUT)

def build(root, output=None):
    root = root.resolve()
    top = Path(git(root, "rev-parse", "--show-toplevel").decode().strip()).resolve()
    if top != root:
        raise ValueError("Build from the root of the SpaghUI Git repository.")
    if git(root, "status", "--porcelain", "--untracked-files=no").strip():
        raise ValueError("Commit or save the tracked source changes before creating a release.")
    version = (root / "VERSION").read_text(encoding="utf-8").strip()
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise ValueError("VERSION must contain a numeric release version, for example 0.1.2.")
    if os.environ.get("GITHUB_REF_TYPE") == "tag" and os.environ.get("GITHUB_REF_NAME") != version:
        raise ValueError(f"The release tag must be {version} (without a v prefix).")
    # Ignore rules normally stop Git from adding personal files. A forced add
    # or a later change to .gitignore can still leave them in the index.
    ignored = git(root, "ls-files", "--cached", "--ignored", "--exclude-per-directory=.gitignore", "-z")
    if ignored:
        first = ignored.split(b"\0", 1)[0].decode("utf-8")
        raise ValueError(f"Tracked file excluded by project ignore rules: {first}")
    names = [name.decode("utf-8") for name in git(root, "ls-files", "-z").split(b"\0") if name]
    dependency_files = [name for name in names if Path(name).name.startswith("requirements") and name.endswith(".txt")]
    if dependency_files != ["requirements.txt"]:
        raise ValueError("The repository must have exactly one dependency file: requirements.txt.")
    files = {}
    sensitive = re.compile(r"(?:[A-Za-z]:[\\/](?:Users[\\/]|SpaghUI[\\/]|ComfyUI))|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|\bgh[pousr]_[A-Za-z0-9]{30,}|\bhf_[A-Za-z0-9]{30,}", re.I)
    for name in names:
        if name == "MANIFEST.sha256":
            raise ValueError("The release manifest must be generated, never tracked.")
        managed_name(name)
        file = root / name
        if not file.resolve().is_relative_to(root) or file.is_symlink() or file.is_junction():
            raise ValueError("Linked source files cannot be included.")
        raw = file.read_bytes()
        if name in BINARY_ASSETS:
            if hashlib.sha256(raw).hexdigest() != BINARY_ASSETS[name]:
                raise ValueError(f"Bundled asset checksum mismatch: {name}")
        else:
            try:
                text = raw.decode("utf-8-sig")
            except UnicodeDecodeError:
                raise ValueError(f"Unexpected binary source file: {name}")
            if sensitive.search(text):
                raise ValueError(f"Personal path or secret detected in: {name}")
            if name.startswith("workflow/"):
                def scan(value):
                    if isinstance(value, dict):
                        for key, child in value.items():
                            if key in {"asset", "clipboard_image"} and child not in (None, "", "demo"):
                                raise ValueError(f"Personal image reference in: {name}")
                            scan(child)
                    elif isinstance(value, list):
                        for child in value:
                            scan(child)
                scan(json.loads(text))
        files[name] = raw
    for required in (*BINARY_ASSETS, "app.py", "VERSION", "requirements.txt", "spaghui_app/launcher.py", "spaghui_app/server.py"):
        if required not in files:
            raise ValueError("Required source file is not tracked: " + required)
    files["MANIFEST.sha256"] = "".join(hashlib.sha256(raw).hexdigest() + "  " + name + "\n"
                                     for name, raw in sorted(files.items())).encode()
    output = output or root / "dist"
    output.mkdir(parents=True, exist_ok=True)
    archive = output / f"SpaghUI-{version}-Windows-x64.zip"
    if archive.exists():
        raise ValueError("This version already has an archive. Choose a new VERSION or a new output directory.")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as bundle:
        for name, raw in sorted(files.items()):
            bundle.writestr("SpaghUI/" + name, raw)
    read_archive(archive)
    checksum = output / f"SpaghUI-{version}-SHA256SUMS.txt"
    checksum.write_text(hashlib.sha256(archive.read_bytes()).hexdigest() + "  " + archive.name + "\n", encoding="utf-8")
    print(archive)
    print(checksum)
    return archive

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=SCRIPT_ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    build(args.project, args.output)

if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"Release build failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
