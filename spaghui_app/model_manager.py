"""Local catalogue and persistent, single-worker model downloads.

No inference dependencies. No remote catalogue, background scans or auto-downloads.
"""
import errno
import hashlib
import hmac
import http.client
import ipaddress
import json
import logging
import math
import os
import re
import shutil
import socket
import stat
import struct
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

import model_paths

CATALOG_DIR = Path(__file__).with_name("model_catalog")
CHUNK = 1024 * 1024
ACTIVE = {"queued", "downloading", "pausing", "cancelling"}
STATES = ACTIVE | {"paused", "error", "complete", "cancelled"}
EXTENSIONS = {".safetensors", ".pth", ".pt", ".gguf"}
RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


def relative_file(value):
    if not isinstance(value, str) or not value or len(value) > 400:
        raise ValueError("Invalid model filename.")
    parts = value.replace("\\", "/").split("/")
    if any(not p or p in {".", ".."} or p.endswith((" ", ".")) or
           p.split(".")[0].upper() in RESERVED or re.search(r'[<>:"|?*\x00-\x1f]', p)
           for p in parts):
        raise ValueError("Use a safe relative model filename.")
    if Path(parts[-1]).suffix.lower() not in EXTENSIONS:
        raise ValueError("Unsupported model file extension.")
    return "/".join(parts)


def public_address(address):
    ip = ipaddress.ip_address(address)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return ip.is_global and not ip.is_multicast and not ip.is_reserved and not getattr(ip, "is_site_local", False)


def validate_url(url, *, redirect=False, resolve=False):
    if not isinstance(url, str) or len(url) > 8192 or re.search(r"[\x00-\x20\\]", url):
        raise ValueError("Invalid download URL.")
    parsed = urllib.parse.urlsplit(url)
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password
            or parsed.fragment or (parsed.query and parsed.query != "download=true" and not redirect) or parsed.port not in (None, 443)):
        raise ValueError("Use a direct public HTTPS URL (without credentials or signed query parameters).")
    host = parsed.hostname.lower().rstrip(".")
    if "." not in host or host.endswith((".localhost", ".local", ".internal")):
        raise ValueError("Download host must be public.")
    try:
        addresses = [ipaddress.ip_address(host)]
    except ValueError:
        addresses = [ipaddress.ip_address(a[4][0]) for a in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)] if resolve else []
    if any(not public_address(a) for a in addresses):
        raise ValueError("Private network downloads are not supported.")
    return parsed


class SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = validate_url(newurl, redirect=True)
        request = super().redirect_request(req, fp, code, msg, headers, newurl)
        if request:
            if req.get_method() == "HEAD":
                request.method = "HEAD"
            if target.hostname != urllib.parse.urlsplit(req.full_url).hostname:
                request.remove_header("Authorization")
        return request


def connect_public(address, timeout=socket._GLOBAL_DEFAULT_TIMEOUT, source_address=None):
    """Resolve once and connect to the checked sockaddr, without a second DNS lookup."""
    host, port = address
    records = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    if not records or any(not public_address(record[4][0]) for record in records):
        raise ValueError("Private network downloads are not supported.")
    last_error = None
    for family, kind, proto, _, sockaddr in records:
        stream = socket.socket(family, kind, proto)
        try:
            if timeout is not socket._GLOBAL_DEFAULT_TIMEOUT:
                stream.settimeout(timeout)
            if source_address:
                stream.bind(source_address)
            stream.connect(sockaddr)
            return stream
        except OSError as exc:
            last_error = exc
            stream.close()
        except BaseException:
            stream.close()
            raise
    raise last_error or OSError("No public download address available.")


class PublicHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._create_connection = connect_public


class PublicHTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, req):
        return self.do_open(PublicHTTPSConnection, req, context=self._context)


def open_download(url, token, offset=0, validator=None, method="GET"):
    parsed = validate_url(url)
    headers = {"User-Agent": "SpaghUI-ModelManager/1", "Accept-Encoding": "identity"}
    if token and parsed.hostname == "huggingface.co":
        headers["Authorization"] = "Bearer " + token
    if offset and validator:
        headers.update(Range=f"bytes={offset}-", **{"If-Range": validator})
    # A proxy can resolve the hostname again and defeat address validation.
    # Keep normal TLS hostname/certificate verification on the original host.
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), PublicHTTPSHandler(), SafeRedirect()).open(
        urllib.request.Request(url, headers=headers, method=method), timeout=20)


def load_catalog(directory=CATALOG_DIR, *, errors=None):
    families, assets, bundles, keys = [], {}, {}, {}
    fields, groups = {}, {}
    for path in sorted(directory.glob("*.json")):
        try:
            family = json.loads(path.read_text(encoding="utf-8"))
            staged = [x.copy() for x in (assets, bundles, keys, fields, groups)]
            _add_family(path, family, families, *staged)
            assets, bundles, keys, fields, groups = staged
        except (ValueError, KeyError, TypeError, OSError, AttributeError, RecursionError) as exc:
            if errors is None:
                raise
            logging.getLogger(__name__).exception("Invalid model catalogue %s", path.name)
            errors.append(path.name + " (" + str(exc)[:140] + ")")
    return families, assets, bundles


def _add_family(path, family, families, assets, bundles, keys, fields_seen, groups):
    if (not isinstance(family, dict)
            or not all(isinstance(family.get(key), str) and family[key].strip() for key in ("id", "title"))
            or family.get("category") not in {"Image", "Video", "Upscale", "Segmentation"}
            or not isinstance(family.get("assets"), list) or not family["assets"]
            or not isinstance(family.get("bundles"), list)):
        raise ValueError("Invalid catalogue family: " + path.name)
    if family["id"] in {f["id"] for f in families}:
        raise ValueError("Duplicate catalogue family.")
    for asset in family["assets"]:
        if not isinstance(asset, dict) or not isinstance(asset.get("id"), str) or not asset["id"].strip():
            raise ValueError("Invalid catalogue asset: " + path.name)
        aid = asset["id"]
        asset["folder"] = model_paths.canonical(asset["folder"])
        if asset["folder"] not in model_paths.FOLDERS:
            raise ValueError("Unknown catalogue folder.")
        asset["file"] = relative_file(asset["file"])
        for field in ("aliases", "suggest_for"):
            if field in asset:
                if not isinstance(asset[field], list):
                    raise ValueError("Invalid catalogue " + field + ".")
                asset[field] = [relative_file(name) for name in asset[field]]
        if "workflow_group" in asset and (not isinstance(asset["workflow_group"], str)
                                           or not asset["workflow_group"].strip()
                                           or asset["folder"] == "loras"):
            raise ValueError("Invalid workflow group: " + aid)
        # Catalogue entries are curated upstream by the native-model contributor.
        # Unlike Direct URL, only pinned Hugging Face publisher files belong here.
        source = validate_url(asset.get("source"))
        url = validate_url(asset.get("url"))
        repo = re.fullmatch(r"/([A-Za-z0-9._-]+)/([A-Za-z0-9._-]+)", source.path)
        if (source.hostname != "huggingface.co" or source.query
                or url.hostname != "huggingface.co" or not repo
                or repo.group(1) != asset.get("publisher")
                or not re.fullmatch(re.escape(source.path) + r"/resolve/[a-fA-F0-9]{40}/.+", url.path)):
            raise ValueError("Catalogue entries must be pinned Hugging Face publisher files: " + aid)
        if asset.get("sha256") is not None and (not isinstance(asset["sha256"], str)
                or not re.fullmatch(r"[a-fA-F0-9]{64}", asset["sha256"])):
            raise ValueError("Invalid catalogue SHA-256.")
        if asset.get("bytes") is not None and (type(asset["bytes"]) is not int or asset["bytes"] <= 0):
            raise ValueError("Invalid catalogue size.")
        if type(asset.get("allow_trailing", False)) is not bool:
            raise ValueError("Invalid allow_trailing flag: " + aid)
        if asset.get("allow_trailing") and (asset["folder"] != "text_encoders"
                or not asset["file"].lower().endswith(".safetensors")
                or not asset.get("sha256") or not asset.get("bytes")):
            raise ValueError("Trailing data requires a pinned text encoder with size and SHA-256: " + aid)
        if aid in assets and assets[aid] != asset:
            raise ValueError("Conflicting catalogue component: " + aid)
        for label in (asset["file"], *asset.get("aliases", []), *asset.get("suggest_for", [])):
            key = asset["folder"], Path(label).name.casefold()
            if keys.setdefault(key, aid) != aid:
                raise ValueError("Ambiguous workflow filename: " + label)
        group = asset.get("workflow_group")
        if group and groups.setdefault(group, asset["folder"]) != asset["folder"]:
            raise ValueError("Workflow group crosses loader types.")
        assets[aid] = asset
    ids = {a["id"] for a in family["assets"]}
    if len(ids) != len(family["assets"]):
        raise ValueError("Duplicate component in family.")
    for bundle in family["bundles"]:
        if (not isinstance(bundle, dict) or not isinstance(bundle.get("id"), str)
                or not isinstance(bundle.get("assets"), list)):
            raise ValueError("Invalid catalogue bundle: " + path.name)
        if bundle["id"] in bundles or not bundle["assets"] or not set(bundle["assets"]) <= ids or len(set(bundle["assets"])) != len(bundle["assets"]):
            raise ValueError("Invalid catalogue bundle.")
        bundles[bundle["id"]] = bundle
    for node_type, fields in family.get("workflow_fields", {}).items():
        if not isinstance(node_type, str) or not isinstance(fields, dict) or not all(isinstance(field, str) and folder in model_paths.FOLDERS for field, folder in fields.items()):
            raise ValueError("Invalid catalogue workflow_fields.")
        for name, folder in fields.items():
            if fields_seen.setdefault((node_type, name), folder) != folder:
                raise ValueError("Conflicting workflow field mapping.")
    families.append({**family, "assets": [a["id"] for a in family["assets"]]})



def safe_target(root, relative):
    root = Path(root).resolve()
    target = root / relative_file(relative)
    if target.resolve() != target or not target.is_relative_to(root):
        raise ValueError("Model destination traverses a symbolic link.")
    return target


def file_identity(path):
    """Fingerprint the exact existing file the user confirmed."""
    return _stat_identity(path.stat(follow_symlinks=False))


def _stat_identity(st):
    if not stat.S_ISREG(st.st_mode):
        raise ValueError("An ordinary model file is required.")
    # Strings preserve nanosecond timestamps and inode IDs across JSON/JS.
    return [str(v) for v in (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)]


def replacement_target(asset, approval, data):
    # The confirmed path must still be a same-name file inside a configured
    # model folder. Never trust a client-supplied absolute path on its own.
    if not isinstance(approval, dict) or not isinstance(approval.get("path"), str):
        raise ValueError("Invalid replacement confirmation.")
    for root in model_paths.roots(asset["folder"], data):
        candidate = root / relative_file(asset["file"])
        if str(candidate) == approval["path"]:
            return safe_target(root, asset["file"])
    raise ValueError("The confirmed file is no longer in a configured model folder.")


def destination(asset, location, data):
    return safe_target(destination_root(asset["folder"], location, data), asset["file"])


def check_replacement(target, approval):
    try:
        if target.resolve() == target and file_identity(target) == approval.get("identity"):
            return
    except (OSError, ValueError):
        pass
    raise ValueError("The existing file changed after confirmation. No file was overwritten; cancel and queue again.")


def loader_formats(folder):
    if folder == "upscale_models":
        return {".safetensors", ".pth", ".pt"}
    return {".safetensors"}


def file_state(path, asset=None, *, replaceable=False, pending_sizes=None, inventory=False):
    """Check metadata only. Never hash a library on open."""
    result = {"path": str(path), "bytes": None, "state": "unreadable"}
    try:
        info = path.stat()
        if not stat.S_ISREG(info.st_mode):
            return result
        if inventory:
            result["identity"] = _stat_identity(info)
            if info.st_nlink > 1 and info.st_ino:
                result["linked"] = True
        size = result["bytes"] = info.st_size
        expected = (asset or {}).get("bytes")
        if not expected and asset and pending_sizes:
            expected = pending_sizes.get((path, asset.get("id")))
        if not size or (expected and size != expected):
            result["state"] = "conflict"
            if size and (path.suffix.casefold() != ".safetensors" or size >= 10):
                result["size_mismatch"] = True
        elif not expected and path.suffix.casefold() == ".safetensors":
            # Never trust a tiny placeholder or a truncated header. Avoid
            # opening arbitrary absolute workflow paths or scanning all weights.
            result["state"] = "unverified"
            if size < 10:
                result["state"] = "conflict"
            elif asset:
                # A catalogue namesake with no reference size is ambiguous.
                # Only read the short header prefix, never the weight data.
                with path.open("rb") as stream:
                    prefix = stream.read(9)
                if (len(prefix) != 9 or prefix[8:] != b"{"
                        or not 2 <= int.from_bytes(prefix[:8], "little") <= min(size - 8, 100_000_000)):
                    result["state"] = "conflict"
        else:
            result["state"] = "installed" if expected else "unverified"
        if replaceable and result["state"] == "conflict" and path.resolve() == path:
            result["replacement"] = {"path": str(path), "identity": file_identity(path)}
    except FileNotFoundError:
        return {"state": "missing", "path": "", "bytes": None}
    except (OSError, RuntimeError, ValueError):
        result["state"] = "unreadable"
    return result


def library_files(roots, names=None):
    """Walk once per root. Only stat candidates required for this view."""
    for root in roots:
        for directory, subdirs, files in os.walk(root, followlinks=False):
            directory = Path(directory)
            subdirs[:] = [n for n in subdirs if not (directory / n).is_symlink()
                          and not getattr(directory / n, "is_junction", lambda: False)()]
            for name in files:
                if names is not None and name.casefold() not in names:
                    continue
                candidate = directory / name
                if candidate.suffix.lower() not in EXTENSIONS:
                    continue
                try:
                    resolved = candidate.resolve()
                    if resolved.is_relative_to(root) and candidate.is_file():
                        yield root, candidate, resolved
                except (OSError, ValueError, RuntimeError):
                    continue


def library_index(folder, roots, names):
    matches = {}
    for _, path, _ in library_files(roots, names):
        matches.setdefault(path.name.casefold(), []).append(path)
    if folder == "BiRefNet":
        for path in model_paths.MODEL_ROOT.glob("*.safetensors"):
            if path.name.casefold() in names and path.is_file() and not path.is_symlink():
                matches.setdefault(path.name.casefold(), []).append(path)
    return matches


def asset_names(asset):
    return [asset["file"], *asset.get("aliases", [])]


def catalogue_paths(asset, state, roots, index):
    """Describe filename precedence using the existing scan, including shadowed files."""
    if not state.get("path"):
        return
    name = Path(state["path"]).name
    if name.casefold() == asset["file"].casefold():
        name = asset["file"]
    # A configured library can also be a subdirectory of another root.
    paths = dict.fromkeys(index.get(name.casefold(), ()))
    state["matches"] = len(paths)
    if len(paths) < 2:
        return
    # Only direct entries are reachable by filename alone. BiRefNet resolves
    # bare names relative to the project models directory.
    search = (model_paths.MODEL_ROOT,) if asset["folder"] == "BiRefNet" else roots
    priority = next((root / name for root in search if root / name in paths), None)
    if priority is not None:
        del paths[priority]
        state["priority_path"] = str(priority)
    state["matching_paths"] = ([str(priority)] if priority else []) + [str(p) for p in paths]


def local_state(asset, data=None, *, roots=None, index=None, pending_sizes=None):
    folder = asset["folder"]
    if roots is None:
        roots = model_paths.roots(folder, data)
    names = asset_names(asset)
    # The first canonical file wins in resolve_model, even if it is broken.
    # Preserve a second, usable path for explicit workflow selection.
    seen, problems = set(), []
    primary = None

    def found(state):
        if primary is None:
            return state
        return {**primary, "alternative": state, "matches": max(2, state.get("matches", 0))}

    for filename in names:
        for root in roots:
            candidate = root / filename
            try:
                if candidate.parent == root and not candidate.exists():
                    continue
                if not candidate.resolve().is_relative_to(root):
                    continue
                state = file_state(candidate, asset, replaceable=filename == asset["file"],
                                   pending_sizes=pending_sizes)
                seen.add(candidate)
                if state["state"] in {"installed", "unverified"}:
                    if index is not None:
                        state["matches"] = len(index.get(candidate.name.casefold(), []))
                    return found(state)
                if state["state"] != "missing":
                    if filename == asset["file"] and primary is None and candidate.is_file():
                        primary = state
                    problems.append(state)
            except (OSError, ValueError, RuntimeError):
                continue
    # Nested copies are selectable, never replacement targets.
    if asset.get("id"):
        if index is None:
            index = library_index(folder, roots, {Path(n).name.casefold() for n in names})
        for name in names:
            paths = index.get(Path(name).name.casefold(), [])
            for path in paths:
                if path in seen:
                    continue
                state = file_state(path, asset, pending_sizes=pending_sizes)
                if state["state"] in {"installed", "unverified"}:
                    return found({**state, "nested": True, "matches": len(paths)})
                if state["state"] != "missing":
                    problems.append({**state, "nested": True})
    if problems:
        return {**(primary or problems[0]), "matches": len(problems)}
    return {"state": "missing", "path": "", "bytes": None}


def destination_root(folder, location, data):
    if location == "local":
        return model_paths.MODEL_ROOT / folder
    if location != "shared":
        raise ValueError("Unknown destination.")
    override = data["folders"].get(folder)
    if override:
        root = Path(override)
        if not root.is_dir():
            raise ValueError("Configured shared model directory is unavailable.")
    elif data["root"]:
        base = Path(data["root"]).resolve()
        if not base.is_dir():
            raise ValueError("Configured shared model root is unavailable.")
        aliases = model_paths.FOLDERS[folder][1]
        candidates = [base / name for name in (folder, *(n for n in aliases if n != folder))]
        root = next((p for p in candidates if p.is_dir()), base / folder)
    else:
        raise ValueError("Configure shared model directories first.")
    return root


def validate_safetensors(path, *, allow_trailing=False):
    size = path.stat().st_size
    with path.open("rb") as stream:
        raw = stream.read(8)
        if len(raw) != 8:
            raise ValueError("Incomplete safetensors header.")
        n = struct.unpack("<Q", raw)[0]
        if not 2 <= n <= min(size - 8, 100_000_000):
            raise ValueError("Invalid safetensors header.")
        def unique_pairs(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError("Duplicate safetensors metadata key.")
                result[key] = value
            return result
        raw_header = stream.read(n)
        if len(raw_header) != n or not raw_header.startswith(b"{"):
            raise ValueError("Invalid safetensors header.")
        header = json.loads(raw_header.decode("utf-8"), object_pairs_hook=unique_pairs)
    if not isinstance(header, dict):
        raise ValueError("Invalid safetensors metadata.")
    bits = {
        "BOOL": 8, "U8": 8, "I8": 8, "F8_E4M3": 8, "F8_E5M2": 8,
        "F8_E8M0": 8, "F8_E4M3FN": 8, "F8_E4M3FNUZ": 8, "F8_E5M2FNUZ": 8,
        "U16": 16, "I16": 16, "F16": 16, "BF16": 16, "U32": 32, "I32": 32,
        "F32": 32, "U64": 64, "I64": 64, "F64": 64, "C64": 64,
        "F4": 4, "F6_E2M3": 6, "F6_E3M2": 6,
    }
    spans = []
    for key, tensor in header.items():
        if key == "__metadata__":
            if not isinstance(tensor, dict) or not all(isinstance(v, str) for v in tensor.values()):
                raise ValueError("Invalid safetensors metadata.")
            continue
        if not isinstance(tensor, dict):
            raise ValueError("Invalid safetensors tensor.")
        offsets = tensor.get("data_offsets")
        if (not isinstance(offsets, list) or len(offsets) != 2 or
                any(type(x) is not int for x in offsets) or not 0 <= offsets[0] <= offsets[1] <= size - 8 - n):
            raise ValueError("Invalid or truncated safetensors data.")
        dtype, shape = tensor.get("dtype"), tensor.get("shape")
        if (not isinstance(dtype, str) or dtype not in bits or not isinstance(shape, list)
                or any(type(dim) is not int or not 0 <= dim <= 2**63 - 1 for dim in shape)):
            raise ValueError("Invalid safetensors dtype or shape.")
        elements = 0 if 0 in shape else 1
        if elements:
            for dim in shape:
                elements *= dim
                if elements > (size - 8 - n) * 8:
                    raise ValueError("Invalid safetensors tensor size.")
        if elements * bits[dtype] != (offsets[1] - offsets[0]) * 8:
            raise ValueError("Safetensors shape does not match data length.")
        spans.append(tuple(offsets))
    if not spans:
        raise ValueError("Empty safetensors checkpoint.")
    # H3 text encoders can legitimately contain trailing bytes.
    end = 0
    for start, stop in sorted(spans):
        if start != end:
            raise ValueError("Invalid safetensors data layout.")
        end = stop
    trailing = size - 8 - n - end
    if trailing and not allow_trailing:
        raise ValueError("Unexpected trailing data in safetensors file.")
    return trailing


def _rename_exclusive(part, target):
    # Both files are in the same directory. Plain POSIX rename can overwrite
    # a file created after the last check, so require an exclusive operation.
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    path, flags = ctypes.c_char_p, ctypes.c_uint
    src, dst = os.fsencode(part), os.fsencode(target)
    if sys.platform.startswith("linux") and hasattr(libc, "renameat2"):
        rename = libc.renameat2
        rename.argtypes = [ctypes.c_int, path, ctypes.c_int, path, flags]
        args = (-100, src, -100, dst, 1)  # AT_FDCWD, RENAME_NOREPLACE
    elif sys.platform == "darwin" and hasattr(libc, "renamex_np"):
        rename = libc.renamex_np
        rename.argtypes = [path, path, flags]
        args = (src, dst, 4)  # RENAME_EXCL
    else:
        raise OSError(errno.ENOSYS, "Exclusive rename unavailable")
    rename.restype = ctypes.c_int
    if rename(*args) != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(target))


def publish(part, target):
    if os.name == "nt":
        os.rename(part, target)
        return
    try:
        os.link(part, target)
    except OSError as exc:
        unsupported = {errno.ENOSYS, errno.EOPNOTSUPP, errno.ENOTSUP, errno.EINVAL,
                       errno.EPERM, errno.EACCES, errno.EMLINK, errno.EXDEV}
        if exc.errno not in unsupported:
            raise
        try:
            _rename_exclusive(part, target)
        except OSError as error:
            if error.errno not in unsupported:
                raise
            raise ValueError("Storage denied safe installation. The verified .part file was kept. "
                             "Check write permissions or use a directory supporting hard links "
                             "or exclusive rename.") from None
    else:
        part.unlink()


def publication_identity(path):
    # A rename may change ctime, but not the file ID, size or content mtime.
    return file_identity(path)[:4]


def _move_exclusive(source, target):
    """Same-volume move. Neither rollback nor staging may overwrite a new file."""
    if os.name == "nt":
        os.rename(source, target)
    else:
        _rename_exclusive(source, target)


def _backup_path(target, operation):
    return target.with_name(".spagh-" + operation + ".bak")


def _restore_backup(backup, target, identity):
    _move_exclusive(backup, target)
    # A rollback also changes ctime on POSIX. Retain the approval for a
    # retry only if the restored object has the original ID, size and mtime.
    restored = file_identity(target)
    if restored[:4] != identity[:4]:
        raise ValueError("The file changed. Refresh Installed and confirm again.")
    identity[:] = restored


def _change_confirmed(target, identity, operation, part=None, verified=None):
    """Claim the directory entry first, then verify the object actually moved."""
    backup = _backup_path(target, operation)
    changed = "The file changed. Refresh Installed and confirm again."
    if target.resolve() != target or file_identity(target) != identity:
        raise ValueError(changed)
    if identity[1] == "0":
        raise ValueError("This storage does not provide a file ID for safe removal or replacement.")
    try:
        _move_exclusive(target, backup)
    except OSError as exc:
        if exc.errno in {errno.ENOSYS, errno.EOPNOTSUPP, errno.EINVAL}:
            raise ValueError("Storage does not support a safe move. The model was left in place.") from exc
        raise
    try:
        # Moving a file can change ctime. Check its ID, length and mtime.
        if publication_identity(backup) != identity[:4]:
            raise ValueError(changed)
        if part is None:
            backup.unlink()
            return
        # A concurrent save may have occupied the original path. Never clobber it.
        if file_identity(part) != verified:
            raise ValueError("Partial file changed before installation.")
        _move_exclusive(part, target)
    except BaseException:
        try:
            _restore_backup(backup, target, identity)
        except OSError as restore_error:
            raise ValueError(f"Could not restore the file safely. Check {target} and {backup}") from restore_error
        raise
    # The new model is installed. A cleanup error must not roll it back.
    try:
        if publication_identity(backup) == identity[:4]:
            backup.unlink()
            return
    except (OSError, ValueError):
        pass
    return f"Installed the model. Check the previous copy at {backup}"


def read_saved_jobs(path):
    return _validate_saved_jobs(json.loads(path.read_text(encoding="utf-8")))


def _validate_saved_jobs(saved):
    if not isinstance(saved, dict) or saved.get("version") != 1 or not isinstance(saved.get("jobs"), list):
        raise ValueError("Invalid download state.")
    seen = set()
    for job in saved["jobs"]:
        if not isinstance(job, dict):
            raise ValueError("Invalid download state.")
        jid = job.get("id")
        if (not isinstance(jid, str) or not re.fullmatch("[a-f0-9]{32}", jid) or jid in seen
                or job.get("state") not in STATES or job.get("folder") not in model_paths.FOLDERS
                or job.get("destination") not in {"local", "shared"}
                or not isinstance(job.get("target"), str) or not job["target"]
                or relative_file(job.get("file")) != job["file"]):
            raise ValueError("Invalid saved download.")
        if ((job.get("asset") is not None and not isinstance(job.get("asset"), str))
                or job.get("retry") not in (None, "restart", "publish")
                or not isinstance(job.get("error", ""), str)
                or not isinstance(job.get("speed", 0), (int, float))
                or not 0 <= job.get("speed", 0) < float("inf")
                or (job.get("publish_identity") and not job.get("total"))):
            raise ValueError("Invalid saved job details.")
        seen.add(jid)
        validate_url(job.get("url"))
        for key in ("expected", "total", "received"):
            value = job.get(key)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError("Invalid saved download size.")
        if job.get("sha256") is not None and (not isinstance(job["sha256"], str)
                or not re.fullmatch("[a-fA-F0-9]{64}", job["sha256"])):
            raise ValueError("Invalid saved digest.")
        if job.get("validator") is not None and not isinstance(job["validator"], str):
            raise ValueError("Invalid saved validator.")
        if job.get("replace") is not None and (not isinstance(job["replace"], dict)
                or not isinstance(job["replace"].get("identity"), list)
                or not isinstance(job["replace"].get("path"), str)):
            raise ValueError("Invalid saved replacement.")
        if job.get("publish_identity") is not None and (not isinstance(job["publish_identity"], list)
                or len(job["publish_identity"]) != 4
                or not all(isinstance(s, str) and s.isdecimal() for s in job["publish_identity"])):
            raise ValueError("Invalid pending publication.")
    return saved["jobs"]


class Interrupted(Exception):
    pass


class ModelManager:
    def __init__(self, project, catalog_dir=CATALOG_DIR, opener=open_download):
        self.project = Path(project)
        self.state_file = self.project / "data" / "model_downloads.json"
        self.catalog_dir = catalog_dir
        self.opener = opener
        self.lock = threading.RLock()
        self.condition = threading.Condition(self.lock)
        self._inventory_key = os.urandom(32)
        self._removing = set()
        self._library_revision = 0
        self.token = os.environ.get("HF_TOKEN", "")
        self.catalog_error = ""
        errors = []
        self.families, self.assets, self.bundles = load_catalog(catalog_dir, errors=errors)
        if errors:
            self.catalog_error = "Skipped invalid catalogues: " + ", ".join(errors)
        # Only user-requested HEAD responses, valid for this server session.
        self._size_hints = {}
        # A manual URL can serve these exact files under a different name.
        self._trailing_hashes = {}
        for asset in self.assets.values():
            if asset.get("allow_trailing"):
                self._trailing_hashes.setdefault(asset["bytes"], set()).add(asset["sha256"].lower())
        self.engine_types = ("pytorch", "tensorrt")
        self.engine_path = None
        self.jobs = []
        self.worker = None
        self.owner = None
        self.initialized = False
        self.state_error = ""
        self.recovery_notice = ""
        self.state_readonly = False

    def _initialize(self):
        if self.initialized:
            return
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self.owner = (self.state_file.parent / "model_downloads.lock").open("a+b")
        try:
            if os.name == "nt":
                import msvcrt
                self.owner.seek(0)
                if self.owner.read(1) == b"":
                    self.owner.write(b"0")
                    self.owner.flush()
                self.owner.seek(0)
                msvcrt.locking(self.owner.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.owner.close()
            self.owner = None
            raise ValueError("Model downloads are managed by another SpaghUI instance.")
        try:
            if self.state_file.exists():
                try:
                    saved = None
                    saved = json.loads(self.state_file.read_text(encoding="utf-8"))
                    self.jobs = _validate_saved_jobs(saved)
                except (ValueError, KeyError, TypeError, RecursionError):
                    backup = self.state_file.with_name("model_downloads.corrupt-" + uuid4().hex + ".json")
                    try:
                        os.replace(self.state_file, backup)
                        self.recovery_notice = "Invalid download history saved as " + backup.name + ". Model and partial files were left untouched."
                    except OSError:
                        self.state_readonly = True
                        self.recovery_notice = "Invalid download history could not be backed up. Repair its permissions before using downloads."
                    self.jobs = []
                    if not self.state_readonly and isinstance(saved, dict) and saved.get("version") == 1 and isinstance(saved.get("jobs"), list):
                        recovered = set()
                        for entry in saved["jobs"]:
                            try:
                                _validate_saved_jobs({"version": 1, "jobs": [entry]})
                            except (ValueError, KeyError, TypeError, RecursionError):
                                continue
                            if entry["id"] not in recovered:
                                recovered.add(entry["id"])
                                self.jobs.append(entry)
                        self.recovery_notice += f" Restored {len(self.jobs)} valid entries."
            for job in self.jobs:
                job.pop("phase", None)
                if job["state"] not in {"complete", "cancelled"} and self._recover_publication(job):
                    continue
                if job["state"] == "cancelling":
                    self._cancel_job(job)
                elif job["state"] in ACTIVE:
                    job["state"] = "paused"
                    job["error"] = "Interrupted by restart. Resume when ready."
                job["speed"] = 0
                if job["state"] in {"paused", "error"}:
                    try:
                        _, part = self._paths(job)
                        job["received"] = part.stat().st_size if part.exists() else 0
                    except (ValueError, OSError, RuntimeError):
                        pass
            self._recover_removals()
            self._try_save()
        except Exception:
            self.owner.close()
            self.owner = None
            raise
        self.initialized = True

    def _save(self):
        if self.state_readonly:
            raise OSError("Download history could not be backed up.")
        temp = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.state_file.parent,
                                    prefix=".model-downloads-", delete=False) as stream:
                temp = Path(stream.name)
                json.dump({"version": 1, "jobs": self.jobs}, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp, self.state_file)
        finally:
            if temp is not None:
                try:
                    temp.unlink(missing_ok=True)
                except OSError:
                    pass
        self.state_error = ""

    def _try_save(self):
        try:
            self._save()
            return True
        except (OSError, ValueError):
            self.state_error = "Could not save download history. Check available disk space and permissions."
            return False

    def _recover_publication(self, job):
        marker = job.get("publish_identity")
        if not marker:
            return False
        try:
            target, part = self._paths(job)
            if job.get("replace"):
                backup = _backup_path(target, job["id"])
                if backup.exists():
                    self.recovery_notice = f"An interrupted installation left a previous copy at {backup}"
                    # Restore only the recorded model and only to a free name.
                    if (not target.exists() and publication_identity(backup) == job["replace"]["identity"][:4]):
                        _restore_backup(backup, target, job["replace"]["identity"])
                        self.recovery_notice = "Restored the original after an interrupted installation. Resume when ready."
                        return False
            if publication_identity(target) != marker:
                return False
            if part.exists() and publication_identity(part) == marker:
                try:
                    part.unlink()
                except OSError:
                    self.recovery_notice = "Recovered completed download; a duplicate partial file could not be removed."
        except (OSError, ValueError, RuntimeError):
            return False
        job.update(state="complete", received=job["total"], speed=0, error="")
        job.pop("retry", None)
        job.pop("phase", None)
        job.pop("publish_identity", None)
        return True

    def busy(self):
        with self.lock:
            return bool(self._removing) or any(j["state"] in ACTIVE for j in self.jobs)

    def has_pending(self):
        with self.lock:
            self._initialize()
            return any(j["state"] not in {"complete", "cancelled"} for j in self.jobs)

    def _asset(self, asset):
        if asset and not asset.get("bytes"):
            size = self._size_hints.get(asset.get("url"))
            if size:
                return {**asset, "bytes": size, "size_source": "lookup"}
        return asset

    def _pending_sizes(self):
        # A dropped workflow can be checked before the first status request.
        # Read history without taking ownership or starting a worker. Use
        # saved paths only as lookup keys for files discovered independently.
        with self.lock:
            try:
                jobs = self.jobs if self.initialized else read_saved_jobs(self.state_file)
            except (OSError, ValueError, KeyError, TypeError, RecursionError):
                return {}  # Normal queue initialization handles recovery.
            sizes = {}
            for job in jobs:
                approval = job.get("replace")
                if not approval or job["state"] in {"complete", "cancelled"} or not job.get("expected"):
                    continue
                asset = self.assets.get(job.get("asset"))
                if (asset and not asset.get("bytes") and approval["path"] == job["target"]
                        and all(job[k] == asset.get(k) for k in ("url", "file", "folder"))
                        and job.get("sha256") == asset.get("sha256")):
                    sizes[Path(job["target"]), asset["id"]] = job["expected"]
            return sizes

    def _remove_ticket(self, folder, name, path, identity):
        # Bind a single inventory row to this server session without keeping a
        # second in-memory index or reading any weights.
        fields = json.dumps([folder, name, str(path), identity]).encode("ascii")
        return hmac.digest(self._inventory_key, fields, "sha256").hex()

    def inventory(self):
        pending_sizes = self._pending_sizes()
        data = model_paths.read_settings()
        entries = {}
        by_name = {(a["folder"], Path(n).name.casefold()): self._asset(a)
                   for a in self.assets.values() for n in asset_names(a)}

        def add(folder, root, path, resolved):
            # A symlink can be visited before its regular target. Never let
            # that disabled row hide the actionable path.
            if resolved in entries and (path != resolved or entries[resolved]["path"] == str(path)):
                return
            asset = by_name.get((folder, path.name.casefold()))
            state = file_state(path, asset, pending_sizes=pending_sizes, inventory=True)
            if state["state"] == "missing":
                return
            if not asset and state["state"] == "unverified":
                state["personal"] = True
            if path.suffix.casefold() not in loader_formats(folder):
                state["state"] = "unsupported"
            name = path.relative_to(root).as_posix()
            identity = state.pop("identity", None)
            item = {"folder": folder, "file": name, **state}
            entries[resolved] = item
            if identity and item.pop("linked", False):
                item["link_group"] = hmac.digest(self._inventory_key, repr(identity[:2]).encode(), "sha256").hex()
            if path != resolved or not identity or state["state"] == "unreadable":
                return
            if relative_file(name) == name:
                item["remove_ticket"] = self._remove_ticket(folder, name, path, identity)

        for folder in model_paths.FOLDERS:
            roots = model_paths.roots(folder, data)
            for root, path, resolved in library_files(roots):
                try:
                    add(folder, root, path, resolved)
                except (OSError, ValueError, RuntimeError):
                    continue
        for path in model_paths.MODEL_ROOT.glob("*.safetensors"):
            if not any(t in path.stem.lower() for t in ("birefnet", "lucida")) or path.is_symlink() or not path.is_file():
                continue
            try:
                add("BiRefNet", model_paths.MODEL_ROOT, path, path.resolve())
            except (OSError, ValueError, RuntimeError):
                continue
        items = sorted(entries.values(), key=lambda a: (a["folder"].casefold(), a["file"].casefold(), a["path"].casefold()))
        return {"files": items}

    def _recover_removals(self):
        # Only the download history owner can recover a staged removal. Never
        # scan model directories for backups or act on an unrecorded file.
        for marker in self.state_file.parent.glob("model-remove-*.json"):
            detail = str(marker)
            try:
                operation = marker.stem[len("model-remove-"):]
                if (not re.fullmatch("[0-9a-f]{32}", operation) or marker.is_symlink()
                        or marker.stat().st_size > 65536):
                    raise ValueError("Invalid removal record.")
                record = json.loads(marker.read_text(encoding="utf-8"))
                folder, name = record["folder"], relative_file(record["file"])
                identity = record["identity"]
                if (folder not in model_paths.FOLDERS or not isinstance(identity, list)
                        or len(identity) != 5 or not all(isinstance(v, str) for v in identity)
                        or identity[1] == "0"):
                    raise ValueError("Invalid removal record.")
                roots = model_paths.roots(folder, model_paths.read_settings())
                if folder == "BiRefNet" and "/" not in name and name.lower().endswith(".safetensors"):
                    roots.append(model_paths.MODEL_ROOT)
                root = next((r for r in roots if str(r / name) == record["target"]), None)
                if root is None:
                    detail = f"{marker} (original path {record['target']})"
                    raise ValueError("Model paths changed.")
                target = safe_target(root, name)
                backup = _backup_path(target, operation)
                detail = f"{backup} (original path {target})"
                try:
                    staged = publication_identity(backup)
                except FileNotFoundError:
                    # No move yet, already rolled back or deletion completed.
                    # Retain the record if the share itself is offline.
                    if not target.parent.is_dir():
                        raise
                else:
                    if staged != identity[:4]:
                        raise ValueError("Unexpected backup file.")
                    _restore_backup(backup, target, identity)
                    self.recovery_notice += f" Restored {target} after an interrupted removal."
                marker.unlink()
            except (OSError, ValueError, KeyError, TypeError, RuntimeError):
                self.recovery_notice += f" Interrupted removal. Check {detail}."

    def _removal_target(self, payload, data):
        folder = payload.get("folder")
        name = relative_file(payload.get("file"))
        ticket = payload.get("remove_ticket")
        if (payload.get("confirmed") is not True or not isinstance(folder, str)
                or folder not in model_paths.FOLDERS or not isinstance(ticket, str)
                or not re.fullmatch("[0-9a-f]{64}", ticket)):
            raise ValueError("Confirm one installed model file at a time.")
        roots = model_paths.roots(folder, data)
        if folder == "BiRefNet" and "/" not in name and name.lower().endswith(".safetensors"):
            roots.append(model_paths.MODEL_ROOT)
        # Reconstruct the path from current settings. Never operate on a path
        # supplied by the browser or fall through to a same-name copy.
        for root in roots:
            if str(root / name) != payload.get("path"):
                continue
            target = safe_target(root, name)
            identity = file_identity(target)
            expected = self._remove_ticket(folder, name, target, identity)
            if not hmac.compare_digest(ticket, expected):
                raise ValueError("The file changed. Refresh Installed and confirm again.")
            return target, identity
        raise ValueError("Model paths changed. Refresh Installed and confirm again.")

    def prepare_removal(self, payload):
        # Resolve potentially remote libraries before taking any execution locks.
        data = model_paths.read_settings()
        try:
            target, identity = self._removal_target(payload, data)
        except FileNotFoundError as exc:
            raise ValueError("File no longer exists. Refresh Installed.") from exc
        except PermissionError as exc:
            raise ValueError("Cannot access this model. Check file permissions.") from exc
        return target, identity, data, payload["folder"], relative_file(payload["file"])

    def reserve_removal(self, prepared):
        target, _, data, _, _ = prepared
        with self.lock:
            self._initialize()
            if self.state_readonly:
                raise ValueError("Repair download history before removing files.")
            if model_paths.read_settings() != data:
                raise ValueError("Model paths changed. Refresh Installed and confirm again.")
            if target in self._removing or any(
                    j["state"] not in {"cancelled", "complete"} and Path(j["target"]) == target
                    for j in self.jobs):
                raise ValueError("Finish the pending operation for this file first.")
            self._removing.add(target)
            self._library_revision += 1

    def finish_removal(self, prepared):
        target, identity, _, folder, name = prepared
        operation = uuid4().hex
        marker = self.state_file.with_name(f"model-remove-{operation}.json")
        backup = _backup_path(target, operation)
        try:
            # Write the original name and identity locally before staging. A
            # process stop leaves a recoverable record, never an anonymous bak.
            with marker.open("x", encoding="utf-8") as stream:
                json.dump({"folder": folder, "file": name, "target": str(target),
                           "identity": identity}, stream)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                _change_confirmed(target, identity, operation)
            finally:
                try:
                    backup.lstat()
                except FileNotFoundError:
                    try:
                        if target.parent.is_dir():
                            marker.unlink(missing_ok=True)
                    except OSError:
                        pass  # Reconciled on next start.
                except OSError:
                    pass
            result = {"removed": str(target)}
            try:
                target.lstat()
            except FileNotFoundError:
                return result
            except OSError:
                pass
            result["refresh"] = True
            return result
        except FileNotFoundError as exc:
            raise ValueError("File no longer exists. Refresh Installed.") from exc
        except PermissionError as exc:
            raise ValueError("Cannot remove the file. Check permissions and close any application using it.") from exc
        finally:
            with self.lock:
                self._removing.discard(target)
                self._library_revision += 1

    def remove(self, payload):
        prepared = self.prepare_removal(payload)
        self.reserve_removal(prepared)
        return self.finish_removal(prepared)

    def catalogue(self):
        data = model_paths.read_settings()
        pending_sizes = self._pending_sizes()
        assets, volumes, shared, download_roots = {}, {}, {}, {}
        grouped = {}
        for aid, asset in self.assets.items():
            grouped.setdefault(asset["folder"], []).append(self._asset(asset))
        # Direct URL also supports folders without a catalogue entry.
        for folder in model_paths.FOLDERS:
            targets = {}
            for location in ("local", "shared"):
                try:
                    root = destination_root(folder, location, data).resolve()
                    parent = root
                    while not parent.exists() and parent != parent.parent:
                        parent = parent.parent
                    volume = (parent.anchor, parent.stat().st_dev)
                    if volume not in volumes:
                        volumes[volume] = shutil.disk_usage(parent).free
                    targets[location] = root, volumes[volume]
                except (ValueError, OSError, RuntimeError):
                    continue
            shared[folder] = "shared" in targets
            download_roots[folder] = {loc: str(root) for loc, (root, _) in targets.items()}
            entries = grouped.get(folder)
            if not entries:
                continue
            roots = model_paths.roots(folder, data)
            names = {Path(n).name.casefold() for a in entries for n in asset_names(a)}
            index = library_index(folder, roots, names)
            for asset in entries:
                state = local_state(asset, roots=roots, index=index, pending_sizes=pending_sizes)
                catalogue_paths(asset, state, roots, index)
                destinations = {}
                for location, (root, free) in targets.items():
                    try:
                        # Display only. The worker always resolves and checks
                        # the destination again before writing or publishing.
                        path = root / asset["file"]
                        if path.parent != root or path.is_symlink() or path.is_dir():
                            path = safe_target(root, asset["file"])
                        target = {"path": str(path), "free": free}
                        if state["state"] in {"conflict", "unreadable"}:
                            target["existing"] = file_state(path, asset, replaceable=True, pending_sizes=pending_sizes)
                        destinations[location] = target
                    except (ValueError, OSError, RuntimeError):
                        continue
                assets[asset["id"]] = {**asset, "local": state, "destinations": destinations}
        return {"families": self.families, "assets": assets, "folders": model_paths.categories(),
                "download_roots": download_roots,
                "workflow_fields": self.workflow_fields(), "catalog_error": self.catalog_error}

    def status(self, since=None):
        with self.lock:
            self._initialize()
            # Settled entries are immutable. If membership and states match,
            # only the in-flight counters and retry details need refreshing.
            signature = "".join(j["id"] + j["state"] for j in self.jobs)
            snapshot = hashlib.sha256(signature.encode("ascii")).hexdigest()
            delta = since == snapshot
            result = []
            for job in self.jobs:
                if delta and job["state"] in {"complete", "cancelled"}:
                    continue
                visible = {k: v for k, v in job.items() if k not in {"url", "validator", "publish_identity"}}
                result.append(visible)
            return {"jobs": result, "token_set": bool(self.token), "state_error": self.state_error,
                    "snapshot": snapshot, "delta": delta, "recovery_notice": self.recovery_notice}

    def configure_token(self, payload):
        token = payload.get("token", "")
        if not isinstance(token, str) or len(token) > 1024 or re.search(r"[^\x21-\x7e]", token):
            raise ValueError("Invalid token.")
        with self.lock:
            self.token = token
        return {"token_set": bool(token)}

    def lookup(self, payload):
        asset = self.assets.get(payload.get("asset"))
        if not asset or not asset.get("url"):
            raise ValueError("No verified source for this component.")
        try:
            with self.opener(asset["url"], self.token, method="HEAD") as reply:
                content_type = reply.headers.get("Content-Type", "").partition(";")[0].strip().lower()
                if (reply.status != 200 or content_type.startswith("text/") or
                        content_type == "application/json" or reply.headers.get("Content-Encoding", "identity") != "identity"):
                    return {"bytes": None}
                length = reply.headers.get("Content-Length")
                size = int(length) if length and length.isdecimal() else None
                if size and not asset.get("bytes"):
                    self._size_hints[asset["url"]] = size
                return {"bytes": size or None}
        except urllib.error.HTTPError as exc:
            raise ValueError(f"HTTP {exc.code}. Check source and permissions.") from None

    def workflow_fields(self):
        # Families may declare extra model selectors without changing the manager.
        mapping = {"load_diffusion_model": {"path": "diffusion_models"},
                   "load_text_encoder": {"path": "text_encoders"}, "load_vae": {"path": "vae"},
                   "load_lora": {"path": "loras"},
                   "ultimate_sd_upscale": {"upscale_model": "upscale_models"}}
        mapping["sdxl_upscale"] = {"upscale_model": "upscale_models"}
        mapping["qwen_model_loader"] = {"path": "models"}
        for engine in self.engine_types:
            mapping[engine] = {"engine": "upscale_models" if engine in {"pytorch", "load_upscale_model"} else "engine"}
        for family in self.families:
            for node_type, fields in family.get("workflow_fields", {}).items():
                mapping.setdefault(node_type, {}).update(fields)
        return mapping

    def loader_choices(self, kind, folder):
        """Limit fixed-purpose loaders even when several families share a folder."""
        groups = {"depth_anything_v2": "Depth Anything V2", "depth_anything_3": "Depth Anything 3",
                  "video_depth_anything": "Video Depth Anything", "load_controlnet": "SDXL · ControlNet Union"}
        fixed = {"controlnet_depth": "controlnet_depth_v2", "controlnet_openpose": "controlnet_vitpose",
                 "controlnet_segmentation": "controlnet_upernet", "load_checkpoint": "sdxl_base_1_0",
                 "ideogram46_magic_prompt": "magic", "ideogram46_magic_diagnostic": "magic"}
        dedicated = {"segformer_face_parsing": "face_parsing", "sam31_image": "sam31",
                     "sam31_interactive": "sam31", "sam31_video": "sam31", "rife": "rife"}
        separate = {*dedicated.values(), "controlnet", "depth_anything", "video_depth_anything", "sdxl"}
        choices = []
        for family in self.families:
            if kind in dedicated and family["id"] != dedicated[kind]:
                continue
            if kind == "load_diffusion_model" and family["id"] in separate:
                continue
            for key in family["assets"]:
                asset = self.assets[key]
                if asset["folder"] != folder or (kind in fixed and key != fixed[kind]):
                    continue
                if kind in groups and asset.get("workflow_group") != groups[kind]:
                    continue
                choices.append(key)
        return list(dict.fromkeys(choices))

    def _automatic_birefnet(self, data):
        # Mirror nodes/birefnet/files.py, including legacy root-level weights.
        root = model_paths.MODEL_ROOT
        names = {}
        for folder in (root / "BiRefNet", root, root / "RMBG" / "BiRefNet"):
            for path in folder.glob("*.safetensors"):
                if path.is_file():
                    names.setdefault(path.name.casefold(), path.relative_to(root).as_posix())
        for name in model_paths.list_models("BiRefNet", data=data):
            names.setdefault(Path(name).name.casefold(), "BiRefNet/" + name)
        for key in sorted(names, key=lambda n: (n != "birefnet-general.safetensors", n)):
            if "birefnet" in key or "lucida" in key:
                return model_paths.resolve_project_model(names[key], data=data)
        return None

    def workflow(self, payload):
        pending_sizes = self._pending_sizes()
        data = model_paths.read_settings()
        mapping = self.workflow_fields()
        nodes = payload.get("nodes", [])
        if not isinstance(nodes, list) or len(nodes) > 5000:
            raise ValueError("Invalid workflow.")
        exact, suggestions, variants = {}, {}, {}
        for aid, asset in self.assets.items():
            folder = asset["folder"]
            for filename in asset_names(asset):
                exact[folder, Path(filename).name.casefold()] = aid
            for filename in asset.get("suggest_for", []):
                suggestions[folder, Path(filename).name.casefold()] = aid
            if group := asset.get("workflow_group"):
                variants.setdefault((folder, group), []).append(aid)

        depth_loaders = {"depth_anything_v2": "Depth Anything V2", "depth_anything_3": "Depth Anything 3",
                         "video_depth_anything": "Video Depth Anything"}
        inspect = payload.get("inspect")
        if inspect is not None and (not isinstance(inspect, str) or not inspect):
            raise ValueError("Invalid loader id.")
        checked, results, notes = {}, [], set()
        def check(kind, folder, name, directory=None):
            engine = folder == "engine"
            filename = name.replace("\\", "/").split("/")[-1].casefold()
            choices = self.loader_choices(kind, folder) if not engine and kind != "qwen_model_loader" else []
            aid = exact.get((folder, filename))
            if aid and choices and aid not in choices:
                return {"file": name, "folder": folder, "asset": None, "alternatives": choices,
                        "reason": "This catalogue file belongs to a different loader."}
            auto = kind == "birefnet" and not name
            reason = ""
            size_mismatch = False
            try:
                if auto:
                    path = self._automatic_birefnet(data)
                    if path is not None:
                        name = path.name
                        aid = exact.get((folder, path.name.casefold()))
                    else:
                        aid = next((k for k, a in self.assets.items() if a["folder"] == folder), None)
                        name = self.assets[aid]["file"] if aid else "BiRefNet (automatic selection)"
                elif not name:
                    item = {"file": "No file selected", "folder": folder, "asset": None,
                            "reason": "Select a model in this loader."}
                    if kind in depth_loaders:
                        item["depth_family"] = depth_loaders[kind]
                    item["alternatives"] = choices
                    return item
                elif kind in {"pytorch", "load_upscale_model"}:
                    try:
                        path = self.engine_path(kind, name) if self.engine_path else None
                    except ValueError:
                        path = None
                elif engine:
                    path = self.engine_path(kind, name) if self.engine_path else None
                elif directory is not None:
                    path = directory / folder / name
                elif kind in {"birefnet", "ultimate_sd_upscale", "sdxl_upscale"}:
                    path = model_paths.resolve_project_model(name, data=data)
                    if kind in {"ultimate_sd_upscale", "sdxl_upscale"} and not path.is_file():
                        path = model_paths.resolve_model(folder, name, data=data)
                else:
                    path = model_paths.resolve_model(folder, name, data=data)
                allowed = loader_formats(folder)
                if kind in depth_loaders:
                    allowed.update((".pth", ".pt"))
                if path is not None and not engine and path.suffix.casefold() not in allowed:
                    reason = "This loader does not support the selected file format."
                elif path is not None:
                    state = file_state(path, self._asset(self.assets.get(aid)), pending_sizes=pending_sizes)
                    if state["state"] in {"installed", "unverified"}:
                        if aid and state["state"] == "unverified":
                            notes.add(f"{name} found. Reference size unknown, contents unverified.")
                        if not inspect:
                            return None
                        return {"file": name, "folder": folder, "asset": aid, "installed": True,
                                "alternatives": [k for k in choices if k != aid]}
                    if state["state"] == "conflict":
                        size_mismatch = state.get("size_mismatch", False)
                        if size_mismatch:
                            reason = "The selected file is present but its size differs from the catalogue."
                        elif path.suffix.casefold() == ".safetensors" and state["bytes"] < 10:
                            reason = "The file size is too small for a safetensors header."
                        else:
                            reason = "The selected file is empty or has an invalid header."
                    elif state["state"] == "unreadable":
                        reason = "The selected file cannot be read."
            except (OSError, RuntimeError, ValueError, KeyError):
                reason = "Invalid or inaccessible path. Reselect the file in the loader."
            depth_group = depth_loaders.get(kind)
            common_path = aid and name.replace("\\", "/") == self.assets[aid]["file"]
            if not reason and aid and not auto and not common_path and (kind == "birefnet" or "/" in name or "\\" in name):
                reason = "The selected path is missing. Reselect the actual file in the loader after installation."
            if directory is not None and not size_mismatch:
                reason = "This loader uses a custom models root. Check the directory selected in the loader."
            if engine:
                reason = "Check the selected engine and its configured directory."
            item = {"file": name, "folder": folder, "asset": aid, "reason": reason}
            if size_mismatch:
                item["size_mismatch"] = True
            anchor = aid or suggestions.get((folder, filename))
            if choices and anchor and anchor not in choices:
                anchor = None
            if depth_group:
                item["alternatives"] = [k for k in variants.get((folder, depth_group), ()) if k != aid]
                item["depth_family"] = depth_group
            elif anchor:
                group = self.assets[anchor].get("workflow_group")
                item["alternatives"] = [k for k in variants.get((folder, group), ()) if k != anchor]
                if kind == "controlnet_depth":
                    # The older ControlNet preprocessor only accepts HF Small.
                    item["alternatives"] = []
                elif not aid:
                    item["alternatives"].insert(0, anchor)
                if kind == "qwen_model_loader":
                    item["alternatives"] = []
                    item["fixed_layout"] = True
                    if directory is not None:
                        item["required_path"] = str(directory / folder / name)
                    item["reason"] = reason or f"Qwen Model Loader requires {folder}/{name} directly under a models root."
            if anchor and not aid and not reason:
                item["reason"] = "The exact filename is not listed. Review the suggested alternative before applying it."
            if choices and (inspect or not anchor) and not item.get("fixed_layout"):
                item["alternatives"] = list(dict.fromkeys(
                    [k for k in item.get("alternatives", []) if k in choices] + [k for k in choices if k != aid]))
                if not anchor:
                    item["reason"] = reason or "No exact catalogue match. Check compatibility before switching."
            return item

        for node in nodes:
            if not isinstance(node, dict) or node.get("mode") in ("mute", "bypass"):
                continue
            params, kind = node.get("params", {}), node.get("type")
            if not isinstance(params, dict) or not isinstance(kind, str):
                continue
            nid = str(node.get("id", ""))
            if inspect and nid != inspect:
                continue
            dynamic = node.get("connected", [])
            dynamic = dynamic if isinstance(dynamic, list) else []
            if dynamic:
                notes.add(f"Node {nid} · partial check. Connected selections are supplied at run time.")
            directory = None
            names = []
            if kind == "qwen_model_loader":
                if "directory" in dynamic or "path" in dynamic:
                    continue
                value = params.get("path", "")
                if isinstance(value, str) and value.strip():
                    directory = Path(value.strip()).expanduser()
                    if not directory.is_absolute():
                        directory = self.project / directory
                names = [(self.assets[k]["file"], self.assets[k]["folder"], None, None)
                         for k in self.bundles.get("qwen21-turbo", {}).get("assets", [])]
                if not names:
                    results.append({"node": nid, "file": "Qwen Image 2.1", "folder": "models",
                                    "asset": None, "reason": "Loader defaults unavailable in the catalogue."})
            elif kind == "model_only_lora_stack":
                if "stack" in dynamic:
                    continue
                try:
                    stack = json.loads(params.get("stack", "[]"))
                    if not isinstance(stack, (list, dict)):
                        raise ValueError()
                    if isinstance(stack, dict) and stack.get("stack_enabled") is False:
                        continue
                    rows = stack.get("rows", []) if isinstance(stack, dict) else stack
                    if not isinstance(rows, list) or any(not isinstance(row, dict)
                            or not isinstance(row.get("name", ""), str) for row in rows):
                        raise ValueError()
                    if inspect and not rows:
                        names.append(("", "loras", "stack", 0))
                    for index, row in enumerate(rows):
                        if row.get("enabled") is False or (not inspect and not row.get("name")):
                            continue
                        strength = row.get("strength", 1)
                        if type(strength) not in (int, float) or not math.isfinite(strength):
                            raise ValueError()
                        names.append((row.get("name", ""), "loras", "stack", index))
                except (TypeError, ValueError, RecursionError, OverflowError):
                    names.clear()
                    results.append({"node": nid, "file": "Invalid LoRA stack", "folder": "loras",
                                    "asset": None, "reason": "Check the LoRA stack in this node."})
            else:
                for field, folder in mapping.get(kind, {}).items():
                    if field in dynamic:
                        continue
                    name = params.get(field, "")
                    names.append((name, folder, field, None))
            for original, folder, field, row_index in names:
                name = original
                if not isinstance(name, str):
                    results.append({"node": nid, "file": "Invalid selection", "folder": folder,
                                    "asset": None, "reason": "Select a file in this loader."})
                    continue
                name = name.strip()
                if not name and not inspect and kind in ("ultimate_sd_upscale", "sdxl_upscale", "load_lora"):
                    continue
                key = (kind, folder, name, directory, row_index if inspect else None)
                if key not in checked:
                    item = checked[key] = check(kind, folder, name, directory)
                    if item:
                        if inspect:
                            item["inspect"] = inspect
                        item["nodes"] = []
                        results.append(item)
                item = checked[key]
                if item:
                    item["nodes"].append(nid)
                    if field and folder != "engine" and (item.get("asset") or item.get("alternatives")):
                        item.setdefault("bindings", []).append({
                            "node": nid, "type": kind, "field": field, "row": row_index, "before": original
                        })
        for item in results:
            if "nodes" in item:
                item["nodes"] = list(dict.fromkeys(item["nodes"]))
                item["node"] = ", ".join(item["nodes"])
        response = {"missing": results, **({"notes": sorted(notes)} if notes else {})}
        if "choice" in payload:
            response["selection"] = self._workflow_selection(results, payload["choice"], data, pending_sizes)
        return response

    def _workflow_selection(self, results, choice, data, pending_sizes):
        """Resolve a freshly checked catalogue option. The server never edits a graph."""
        if not isinstance(choice, dict) or not choice.get("bindings"):
            raise ValueError("Invalid loader selection.")
        item = next((r for r in results if r.get("bindings") == choice["bindings"]), None)
        aid = choice.get("asset")
        if (not item or not isinstance(aid, str) or aid not in self.assets
                or (aid != item.get("asset") and aid not in item.get("alternatives", []))):
            raise ValueError("The workflow selection changed. Refresh Current workflow.")
        asset = self._asset(self.assets[aid])
        folder = asset["folder"]
        state = local_state(asset, data, pending_sizes=pending_sizes)
        state = state.get("alternative", state)
        if (folder != item["folder"] or state["state"] not in {"installed", "unverified"}
                or choice.get("path") != state["path"]):
            raise ValueError("The selected model is missing or changed. Refresh Current workflow.")
        path = Path(state["path"]).resolve()
        value = model_paths.relative_choice(folder, path, data=data)
        # Project-based pickers expect the folder prefix, including BiRefNet.
        if item["bindings"][0]["field"] == "engine" and folder == "upscale_models":
            kind = item["bindings"][0]["type"]
            if Path(value).is_absolute() or not self.engine_path:
                raise ValueError("Select this directory in the node properties first.")
            if Path(value).name != value or self.engine_path(kind, value) != path:
                value = "upscale_models/" + value
            resolved = self.engine_path(kind, value)
        elif folder in {"BiRefNet", "upscale_models"}:
            if not Path(value).is_absolute():
                value = folder + "/" + value
            elif path.parent == model_paths.MODEL_ROOT.resolve():
                value = path.name
            resolved = model_paths.resolve_project_model(value, data=data)
        else:
            resolved = model_paths.resolve_model(folder, value, data=data)
        if resolved != path or not path.is_file() or path.suffix.casefold() not in loader_formats(folder):
            raise ValueError("The loader cannot resolve the installed model. Refresh Current workflow.")
        return {"value": value, "state": state["state"], "bindings": item["bindings"]}

    def enqueue(self, payload):
        # Never skip a download on the basis of an inventory that changed
        # while scanning. Bound retries when several tabs are active.
        for _ in range(3):
            result = self._enqueue_once(payload)
            if result is not None:
                return result
        raise ValueError("The model library changed. Refresh the catalogue and try again.")

    def _enqueue_once(self, payload):
        with self.condition:
            self._initialize()
            revision = self._library_revision
        data = model_paths.read_settings()
        location = payload.get("destination", "local")
        if location not in ("local", "shared"):
            raise ValueError("Unknown destination.")
        if payload.get("manual"):
            item = payload["manual"]
            if not isinstance(item, dict):
                raise ValueError("Invalid manual download.")
            folder = model_paths.canonical(item.get("folder"))
            if folder not in model_paths.FOLDERS:
                raise ValueError("Unknown model folder.")
            filename = relative_file(item.get("file"))
            if not filename.lower().endswith(".safetensors"):
                raise ValueError("Manual downloads accept safetensors only.")
            url = item.get("url")
            validate_url(url)
            targets = [{"id": None, "file": filename, "folder": folder, "url": url}]
        elif payload.get("bundle") in self.bundles:
            targets = [self.assets[k] for k in self.bundles[payload["bundle"]]["assets"]]
        elif payload.get("asset") in self.assets:
            targets = [self.assets[payload["asset"]]]
        else:
            raise ValueError("Choose a model or bundle.")
        approval = payload.get("replace")
        # A browser confirmation only constrains the server's own choice.
        # Never use the submitted path as the destination.
        confirmed = None
        if "confirmed_target" in payload:
            shown = payload["confirmed_target"]
            if len(targets) != 1 or not isinstance(shown, str):
                raise ValueError("Invalid download destination confirmation.")
            confirmed = destination(targets[0], location, data)
            if (Path(shown) != confirmed or (approval is not None and
                    (not isinstance(approval, dict) or approval.get("path") != str(confirmed)))):
                raise ValueError("Download destination changed. Refresh the catalogue and confirm again.")
        if approval is not None and (payload.get("manual") or payload.get("bundle") or
                                     len(targets) != 1 or not targets[0].get("id")):
            raise ValueError("Confirm replacement of one catalogue file at a time.")

        # A fixed-layout loader cannot use a namesake in a subfolder.
        # Authorise only the selected destination, never a path from the graph.
        exact = payload.get("fixed_layout") is True
        if exact and (confirmed is None or payload.get("asset") not in
                      self.bundles.get("qwen21-turbo", {}).get("assets", [])
                      or payload.get("manual") or payload.get("bundle")):
            raise ValueError("Invalid fixed-layout download.")

        # Library lookups can stall on remote storage. Only serialize the
        # final path checks, duplicate detection and durable queue update.
        indexes = {}
        if len(targets) > 1:
            by_folder = {}
            for asset in targets:
                by_folder.setdefault(asset["folder"], set()).update(
                    Path(n).name.casefold() for n in asset_names(asset))
            for folder, names in by_folder.items():
                roots = model_paths.roots(folder, data)
                indexes[folder] = library_index(folder, roots, names)

        available = {}
        if approval is None and not exact and not payload.get("manual"):
            for asset in targets:
                state = local_state(self._asset(asset), data, index=indexes.get(asset["folder"]))
                if state["state"] in {"installed", "unverified"} or state.get("alternative"):
                    match = state.get("alternative") or state
                    available[asset["folder"], asset["file"].casefold()] = Path(match["path"])

        with self.condition:
            if revision != self._library_revision:
                return None
            if self._removing.intersection(available.values()):
                raise ValueError("Removal in progress. Try again when it finishes.")
            if model_paths.read_settings() != data:
                raise ValueError("Model directories changed. Refresh the catalogue and confirm again.")
            if confirmed is not None and destination(targets[0], location, data) != confirmed:
                raise ValueError("Download destination changed. Refresh the catalogue and confirm again.")
            additions, skipped, unavailable = [], [], []
            queued = {(j["folder"], j["file"].casefold()) for j in self.jobs
                      if j["state"] not in {"cancelled", "complete"}}
            for asset in targets:
                asset = self._asset(asset)
                key = (asset["folder"], asset["file"].casefold())
                if key in queued or key in available:
                    if payload.get("manual"):
                        raise ValueError("This filename is already in the download queue. Check Downloads or choose another name.")
                    skipped.append(asset["file"])
                    continue
                # Installation discovery spans libraries, overwrite permission
                # only applies to the exact path confirmed by the user.
                if approval is not None:
                    target = replacement_target(asset, approval, data)
                    existing = file_state(target, asset, replaceable=True)
                    if approval != existing.get("replacement"):
                        raise ValueError("The existing file changed. Refresh the catalogue and confirm again.")
                    check_replacement(target, approval)
                    approval = {**approval, "identity": approval["identity"].copy()}
                    local_roots = model_paths.roots(asset["folder"], {"root": "", "folders": {}})
                    location = "local" if any(target.is_relative_to(r) for r in local_roots) else "shared"
                else:
                    target = confirmed if confirmed is not None else destination(asset, location, data)
                    if payload.get("manual") and target.exists():
                        raise ValueError(f"A file already exists at {target}. Choose a different filename or destination.")
                    existing = file_state(target, asset)
                    if existing["state"] in {"installed", "unverified"}:
                        skipped.append(asset["file"])
                        continue
                    if existing["state"] != "missing":
                        reason = ("replacement confirmation required" if existing["state"] == "conflict"
                                  else "file inaccessible" if existing["state"] == "unreadable" else "destination exists")
                        unavailable.append(asset["file"] + " (" + reason + ")")
                        continue
                if target in self._removing:
                    raise ValueError("Removal in progress. Try again when it finishes.")
                if not asset.get("url"):
                    unavailable.append(asset["file"])
                    continue
                queued.add(key)
                additions.append({"id": uuid4().hex, "asset": asset["id"], "folder": asset["folder"],
                    "file": asset["file"], "url": asset["url"], "target": str(target), "destination": location,
                    "expected": asset.get("bytes"), "sha256": asset.get("sha256"),
                    "state": "queued", "received": 0, "total": asset.get("bytes"), "speed": 0,
                    "validator": None, "error": "",
                    **({"replace": approval} if approval is not None else {})})
            if not additions:
                return {"added": 0, "skipped": skipped, "unavailable": unavailable}
            self.jobs.extend(additions)
            try:
                if not self._try_save():
                    raise ValueError(self.state_error)
            except BaseException:
                for j in additions:
                    self.jobs.remove(j)
                raise
            if additions:
                self._start()
            return {"added": len(additions), "skipped": skipped, "unavailable": unavailable,
                    "job_ids": [job["id"] for job in additions]}

    def _start(self):
        if self.worker is None or not self.worker.is_alive():
            self.worker = threading.Thread(target=self._loop, name="model-downloads", daemon=True)
            self.worker.start()
        self.condition.notify_all()

    def _paths(self, job):
        data = model_paths.read_settings()
        approval = job.get("replace")
        target = replacement_target(job, approval, data) if approval is not None else destination(job, job["destination"], data)
        if str(target) != job["target"]:
            raise ValueError("Model directories changed. Cancel and queue a new download after restoring the original directory.")
        if not re.fullmatch("[a-f0-9]{32}", job["id"]):
            raise ValueError("Invalid download ID.")
        part = target.with_name(target.name + "." + job["id"] + ".part")
        if part.is_symlink() or part.resolve() != part:
            raise ValueError("Invalid partial file.")
        return target, part

    def action(self, payload):
        with self.condition:
            self._initialize()
            job = next((j for j in self.jobs if j["id"] == payload.get("id")), None)
            if not job:
                raise ValueError("Unknown download.")
            action = payload.get("action")
            state = job["state"]
            if job.get("phase") == "publishing" and state == "downloading":
                raise ValueError("Installation is finishing. Wait for it to complete.")
            previous = dict(job)
            index = self.jobs.index(job)
            if action == "pause" and state in {"queued", "downloading"}:
                job["state"] = "pausing" if state == "downloading" else "paused"
            elif action == "resume" and state in {"paused", "error"}:
                if "retry" in payload and payload["retry"] != job.get("retry"):
                    raise ValueError("Download status changed. Review the current action and try again.")
                if not self._recover_publication(job):
                    self._paths(job)
                    job.update(state="queued", error="")
            elif action == "cancel" and state in {"queued", "downloading", "pausing", "paused", "error"}:
                job["state"] = "cancelling"
            elif action == "forget" and state in {"complete", "cancelled"}:
                self.jobs.remove(job)
            else:
                raise ValueError("Action unavailable in this state.")
            # Make the intent durable before deleting a partial or reporting success.
            if not self._try_save():
                if action == "forget":
                    self.jobs.insert(index, job)
                job.clear()
                job.update(previous)
                raise ValueError(self.state_error)
            if action == "cancel" and state not in {"downloading", "pausing"}:
                self._cancel_job(job)
                if not self._try_save():
                    raise ValueError(self.state_error)
            if job["state"] == "queued":
                self._start()
            return {"ok": True}

    def _cancel_job(self, job):
        error = ""
        try:
            _, part = self._paths(job)
            part.unlink(missing_ok=True)
        except (OSError, ValueError, RuntimeError):
            # Never delete using a stale path after the configured library moves.
            # Let the user discard the job so it cannot block settings changes.
            error = "Cancelled. Partial file could not be safely removed; it may remain in the original directory."
        job.update(state="cancelled", received=0, speed=0, error=error)
        job.pop("phase", None)
        job.pop("retry", None)
        job.pop("publish_identity", None)

    def _check(self, job):
        with self.lock:
            if job["state"] in {"pausing", "cancelling"}:
                raise Interrupted()

    def _loop(self):
        while True:
            with self.condition:
                job = next((j for j in self.jobs if j["state"] == "queued"), None)
                if job is None:
                    self.condition.wait()
                    continue
                job.update(state="downloading", speed=0, error="", phase="connecting")
                if not self._try_save():
                    job.update(state="error", speed=0, error=self.state_error)
                    # Do not keep the application busy with a queue we cannot persist.
                    for pending in self.jobs:
                        if pending["state"] == "queued":
                            pending.update(state="paused", speed=0, error=self.state_error)
                    continue
            try:
                self._download(job)
            except Exception as exc:
                # A remote move may have succeeded despite a transport error.
                # Probe on a private copy, retaining the publication reservation
                # while the storage replies. Other jobs can still be controlled.
                with self.lock:
                    probe = None
                    if job.get("publish_identity"):
                        probe = dict(job)
                        if job.get("replace"):
                            approval = job["replace"]
                            probe["replace"] = {**approval, "identity": approval["identity"].copy()}
                recovered = probe is not None and self._recover_publication(probe)
                with self.lock:
                    job.pop("phase", None)
                    if probe and probe.get("replace"):
                        job["replace"] = probe["replace"]
                    if recovered:
                        job.update(state="complete", received=job["total"], error="")
                        job.pop("retry", None)
                        job.pop("publish_identity", None)
                    elif job["state"] == "cancelling":
                        self._cancel_job(job)
                    elif job["state"] == "pausing":
                        job.update(state="paused", error="")
                    else:
                        if isinstance(exc, urllib.error.HTTPError):
                            error = f"HTTP {exc.code}. Check source, permissions and Hugging Face token."
                        elif isinstance(exc, ValueError):
                            error = str(exc)[:500]
                        else:
                            error = type(exc).__name__ + ". Check network, disk space and permissions."
                        job.update(state="error", error=error)
                    job["speed"] = 0
                    self._try_save()

    def _download(self, job):
        target, part = self._paths(job)
        if job.get("replace") is not None:
            check_replacement(target, job["replace"])
        elif target.exists():
            raise ValueError("Destination already exists; no file was overwritten.")
        target.parent.mkdir(parents=True, exist_ok=True)
        target, part = self._paths(job)
        part_bytes = part.stat().st_size if part.exists() else 0
        self._check(job)
        restart = job.get("retry") == "restart"
        offset = part_bytes if job.get("validator") and not restart else 0
        # A completed, verified partial may be waiting for a locked target.
        # Revalidate it locally even if the source has no range validator.
        if part_bytes and part_bytes == job.get("total") and not restart:
            if offset or job.get("sha256") or publication_identity(part) == job.get("publish_identity"):
                self._finish(job, target, part, part_bytes)
                return
        if job.get("expected") and shutil.disk_usage(target.parent).free < max(0, job["expected"] - part_bytes):
            raise ValueError("Not enough disk space.")
        try:
            response = self.opener(job["url"], self.token, offset, job.get("validator") if offset else None)
        except urllib.error.HTTPError as exc:
            if not offset or exc.code != 416:
                raise
            exc.close()
            with self.lock:
                job["retry"] = "restart"
            raise ValueError("HTTP 416. This server refused the saved position. Restart the download.") from None
        with response as reply:
            self._check(job)
            code = reply.status
            headers = reply.headers
            content_type = headers.get("Content-Type", "").lower()
            if ("text/" in content_type or "application/json" in content_type or
                    headers.get("Content-Encoding", "identity").lower() != "identity"):
                raise ValueError("Source did not return a raw model file.")
            etag = headers.get("ETag", "")
            validator = etag if etag and not etag.startswith("W/") else headers.get("Last-Modified")
            length = headers.get("Content-Length", "")
            length = int(length) if length.isdecimal() else None
            if code == 206:
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", headers.get("Content-Range", ""))
                if not offset or not match or validator != job.get("validator"):
                    with self.lock:
                        job["retry"] = "restart"
                    raise ValueError("Remote file changed or refused safe resume. Restart the download.")
                start, end, total = map(int, match.groups())
                if (start != offset or start > end or end != total - 1 or
                        job.get("total") not in (None, total) or
                        (length is not None and end-start+1 != length)):
                    with self.lock:
                        job["retry"] = "restart"
                    raise ValueError("Invalid partial response.")
            elif code == 200:
                offset, total = 0, length
            else:
                raise ValueError("Unexpected HTTP response.")
            if not total or (job.get("expected") and job["expected"] != total):
                raise ValueError("Missing or unexpected remote file size.")
            # A full 200 response truncates the previous partial file. Its space
            # is reusable; count it even when the server ignores Range.
            reusable = offset if offset else part_bytes
            if shutil.disk_usage(target.parent).free < max(0, total - reusable):
                raise ValueError("Not enough disk space.")
            # Truncate stale data before persisting a new validator.
            with part.open("ab" if offset else "wb") as stream:
                with self.lock:
                    job.pop("publish_identity", None)
                    job.pop("retry", None)
                    job.update(total=total, received=offset, validator=validator, phase="downloading")
                    if not self._try_save():
                        raise ValueError(self.state_error)
                # Hash fresh transfers incrementally. Re-read resumed transfers
                # and replacements in full before publication.
                hash_needed = job.get("sha256") or (
                    job["folder"] == "text_encoders" and total in self._trailing_hashes)
                digest = hashlib.sha256() if hash_needed and not offset and not job.get("replace") else None
                received, last, stamp = offset, offset, time.monotonic()
                while True:
                    self._check(job)
                    block = reply.read(CHUNK)
                    if not block:
                        break
                    received += len(block)
                    if received > total:
                        with self.lock:
                            job["retry"] = "restart"
                        raise ValueError("Download exceeded expected size. Restart the download.")
                    if stream.write(block) != len(block):
                        raise OSError("Short write.")
                    if digest is not None:
                        digest.update(block)
                    now = time.monotonic()
                    with self.lock:
                        job["received"] = received
                        if now - stamp >= .5:
                            job["speed"] = (received - last) / (now - stamp)
                            stamp, last = now, received
                stream.flush()
                os.fsync(stream.fileno())
                written = os.fstat(stream.fileno())
            if part.stat().st_size != total:
                raise ValueError("Incomplete download. Resume to continue.")
        identity = [str(x) for x in (written.st_dev, written.st_ino, written.st_size, written.st_mtime_ns)]
        self._finish(job, target, part, total, digest, identity)

    def _finish(self, job, target, part, total, digest=None, written=None):
        self._check(job)
        with self.lock:
            job.update(phase="verifying", speed=0, received=total)
        validated_identity = file_identity(part)
        # Windows updates the last-write timestamp when the writer closes.
        fields = 3 if os.name == "nt" else 4
        if written is not None and validated_identity[:fields] != written[:fields]:
            raise ValueError("Partial file changed before verification.")
        if part.stat().st_size != total or job.get("expected") not in (None, total):
            raise ValueError("Incomplete download.")
        try:
            trailing = 0
            if target.suffix.lower() == ".safetensors":
                allowed = self._trailing_hashes.get(total) if job["folder"] == "text_encoders" else None
                trailing = validate_safetensors(part, allow_trailing=bool(allowed))
            if job.get("sha256") or trailing:
                if digest is None:
                    digest = hashlib.sha256()
                    with part.open("rb") as stream:
                        for block in iter(lambda: stream.read(CHUNK), b""):
                            self._check(job)
                            digest.update(block)
                actual = digest.hexdigest().lower()
                if job.get("sha256") and actual != job["sha256"].lower():
                    raise ValueError("SHA-256 mismatch.")
                if trailing and actual not in allowed:
                    raise ValueError("Unexpected trailing data in safetensors file.")
        except (ValueError, RecursionError) as exc:
            with self.lock:
                job["retry"] = "restart"
                job.pop("publish_identity", None)
            raise ValueError(f"{exc} Restart the download.") from None
        # Check the final paths outside the queue lock. The active job
        # reserves its target and prevents changes to model directories.
        target, part = self._paths(job)
        if file_identity(part) != validated_identity:
            raise ValueError("Partial file changed during verification.")
        approval = job.get("replace")
        if approval is not None:
            check_replacement(target, approval)
        elif target.exists():
            raise ValueError("Destination already exists. No file was overwritten.")
        with self.lock:
            self._check(job)
            job.update(total=total, received=total, publish_identity=validated_identity[:4],
                       phase="publishing", retry="publish")
            if not self._try_save():
                raise ValueError(self.state_error)
        # Keep the short commit non-cancellable for this job only. Network
        # storage must not block status, pause or cancel for unrelated jobs.
        warning = None
        if approval is not None:
            check_replacement(target, approval)
            identity = approval["identity"].copy()
            try:
                warning = _change_confirmed(target, identity, job["id"], part, validated_identity)
            except PermissionError:
                raise ValueError("Cannot replace the existing file. Close any workflow using it, then retry installation.") from None
            finally:
                # A rollback can change ctime. Publish the retry identity under lock.
                if identity != approval["identity"]:
                    with self.lock:
                        job["replace"] = {**approval, "identity": identity}
        else:
            if file_identity(part) != validated_identity:
                raise ValueError("Partial file changed before installation.")
            publish(part, target)
        with self.lock:
            if warning:
                self.recovery_notice = warning
            job.update(state="complete", received=total, speed=0, error="")
            job.pop("phase", None)
            job.pop("retry", None)
            job.pop("publish_identity", None)
            self._try_save()
