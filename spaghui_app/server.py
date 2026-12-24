import argparse
import hashlib
import io
import json
import os
import platform
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from collections import OrderedDict
from copy import deepcopy
from dataclasses import replace
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import count
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter
from urllib.parse import parse_qs, quote, unquote, urlsplit
from uuid import uuid4

from PIL import Image

import imaging
import preview_cache
from app_paths import APP_ROOT, PROJECT_ROOT
from color_models import CMYK_ALPHA, alpha_channel, display_image, model_of
from diffusion.values import COMPONENT_FOLDERS, MODEL_ROOT
import model_paths
from execution import RunStopped, Runs
from graph_values import ImageComparison, InactiveOutput, Lut3D, Series, check_type, json_value, kind_of, resolve_output
from local_nodes import _argument
from media_files import MAX_UPLOAD, UPLOAD_ID, commit as commit_exports, decode_base64, exports, save_upload
from media_files import save_upload_stream, temporary_exports
from nodes import NODE_PACKAGES, Node, discover, english_label
import node_extensions
from spaghui_app import mcp_editor, mcp_results
from spaghui_app.custom_nodes_manager import CustomNodesManager
from spaghui_app.model_manager import ModelManager
from spaghui_app.registry_browser import RegistryBrowser
from spaghui_app.pack_installer import PackInstaller, list_versions, repo_parts
from spaghui_app.pack_versions import ReleaseCache
from nodes.cluster import TYPES as CLUSTER_TYPES
from nodes.color import process as color_value
from nodes.curve import curve_native
from nodes.source import DEMO, load_asset, store_asset
from studio_log import enable_terminal, history as log_history, log
from system_usage import hardware_summary, system_usage
from spaghui_app.updates import UpdateManager, restart_application
from sound_values import AUDIO_EXTENSIONS, Audio
from workflow_files import NameConflict, browse as browse_workflows, folder_path, manage as manage_workflows
from workflow_files import LOCK as WORKFLOW_LOCK, workflow_name
from workflow_files import read as read_workflow, save_in as save_workflow

ROOT = PROJECT_ROOT
WEB_ROOT = APP_ROOT / "web"
NODE_ROOT = ROOT / "nodes"
MODELS = MODEL_ROOT
SETTINGS = ROOT / "data" / "settings.json"
MCP_SETTINGS = ROOT / "data" / "mcp.json"
MCP_DISABLED = "MCP is disabled. Open MCP in the SpaghUI toolbar to enable it."
MCP_GATE = threading.Lock()
OUTPUTS = ROOT / "data" / "outputs"
WORKFLOWS = ROOT / "workflow"
TMP = ROOT / "tmp"
CATALOG = discover()
CUSTOM_NODES = CustomNodesManager(ROOT)
MODEL_DOWNLOADS = ModelManager(ROOT)
REGISTRY_BROWSER = RegistryBrowser(ROOT)
PACK_INSTALLER = PackInstaller(CUSTOM_NODES, REGISTRY_BROWSER)
RELEASE_CACHE = ReleaseCache(ROOT, list_versions, lambda url: "https://github.com/" + "/".join(repo_parts(url)))
CUSTOM_NODES.load(CATALOG, NODE_PACKAGES)
MODEL_FORMATS = {kind: node.models for kind, node in CATALOG.items() if node.models}
NODE_DESCRIPTIONS = {kind: node.describe() for kind, node in CATALOG.items()}
NODE_WEB = {}
NODE_ROUTES = []
for package in dict.fromkeys(NODE_PACKAGES.values()):
    routes = getattr(package, "ROUTES", None)
    if routes:
        NODE_ROUTES.append(routes)
for kind in CATALOG:
    module = NODE_PACKAGES[kind]
    package = Path(module.__file__).resolve().parent
    web = (package / "web").resolve()
    entry = getattr(module, "WEB_MODULES", {}).get(kind, "index.js")
    asset = (web / entry).resolve()
    if web.is_relative_to(package) and asset.is_relative_to(web) and asset.is_file():
        NODE_WEB[kind] = web
        NODE_DESCRIPTIONS[kind]["web"] = f"/nodes/{quote(kind)}/web/{quote(entry)}"

NODE_WEB_ROUTE = re.compile(r"/nodes/([^/]+)/web/(.+)")
JS_MIME = "text/javascript; charset=utf-8"
NODE_WEB_TYPES = {
    ".js": JS_MIME,
    ".mjs": JS_MIME,
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".woff2": "font/woff2",
    ".woff": "font/woff",
    ".ttf": "font/ttf",
    ".otf": "font/otf",
    ".html": "text/html; charset=utf-8",
}
model_directories = dict.fromkeys(MODEL_FORMATS)
IDENTIFIER = re.compile(r"[a-zA-Z0-9_-]{1,48}")
RUN_LOCK = threading.Lock()
PICKER_LOCK = threading.Lock()
MEDIA_DIRS = ROOT / "data" / "media_picker.json"
MEDIA_DIRS_LOCK = threading.Lock()
MEDIA_SELECTIONS = count(1)
MEDIA_LAST_SUCCESS = {}
VIDEO_EXTENSIONS = (".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v")
CACHE_LIMIT = 192 * 1024 * 1024
CACHE = OrderedDict()
CACHE_BYTES = 0
RUNS = Runs()
INSTALL_GATE = threading.Lock()
def update_jobs_busy():
    state = RUNS.queue_status()
    return bool(state["active"] or state["pending"] or PACK_INSTALLER.status()["state"] == "running" or MODEL_DOWNLOADS.busy())
UPDATES = UpdateManager(ROOT, is_busy=update_jobs_busy)
RUN_ROUTE = re.compile(r"/api/runs/([a-f0-9]{32})(?:/(pause|resume|stop|result/((?:[a-zA-Z0-9_-]{1,48}/){0,8}[a-zA-Z0-9_-]{1,48})))?")
AUDIO_PREVIEW_ROUTE = re.compile(rf"/api/audio/({UPLOAD_ID.pattern})/preview")
MAX_AUDIO_UPLOAD = 256 * 1024 * 1024
MAX_IMAGE_UPLOAD = 160 * 1024 * 1024
CLUSTER_PORTS = {"cluster_input", "cluster_output"}
CLUSTER_KINDS = dict(CLUSTER_TYPES)
CLUSTER_WIDGETS = {"number", "text", "boolean", "color"}


def read_model_directories():
    directories = dict.fromkeys(MODEL_FORMATS)
    try:
        saved = json.loads(SETTINGS.read_text(encoding="utf-8"))
        if not isinstance(saved, dict):
            raise ValueError("Invalid settings format.")
    except FileNotFoundError:
        return directories
    except (OSError, ValueError) as exc:
        log.warning("Could not read the model directory setting · %s", exc)
        return directories
    for kind, spec in MODEL_FORMATS.items():
        key = spec.settings_key
        if isinstance(saved.get(key), str) and Path(saved[key]).is_absolute():
            directories[kind] = Path(saved[key])
    return directories


def scan_models(directory, extensions):
    directory = directory.resolve()
    if not directory.is_dir():
        raise ValueError("The model directory could not be found. Choose an existing directory.")
    return sorted(
        (file.name for file in directory.iterdir()
         if file.suffix.lower() in extensions and file.is_file()
         and file.resolve().parent == directory),
        key=str.casefold,
    )


def mcp_enabled():
    try:
        return json.loads(MCP_SETTINGS.read_text(encoding="utf-8")).get("enabled") is True
    except (OSError, ValueError, AttributeError):
        return False


EDITOR = mcp_editor.EditorBridge(mcp_enabled)


def mcp_settings():
    return {"enabled": mcp_enabled(), "projectRoot": str(ROOT),
            "clientConfig": {"mcpServers": {"spaghui": {
                "command": sys.executable, "args": [str(ROOT / "app.py"), "--mcp"],
            }}}}


def set_mcp_enabled(payload):
    if not isinstance(payload, dict) or type(payload.get("enabled")) is not bool:
        raise ValueError("MCP enabled must be a boolean.")
    enabled = payload["enabled"]
    with MCP_GATE:
        if enabled != mcp_enabled():
            MCP_SETTINGS.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=MCP_SETTINGS.parent, delete=False) as pending:
                temporary = Path(pending.name)
            try:
                temporary.write_text(json.dumps({"enabled": enabled}) + "\n", encoding="utf-8")
                temporary.replace(MCP_SETTINGS)
            finally:
                temporary.unlink(missing_ok=True)
            EDITOR.reset()
        return mcp_settings()


def default_model_directory(kind):
    if kind == "load_upscale_model":
        return model_paths.preferred_directory("upscale_models")
    return MODELS


def model_directory(kind):
    return model_directories[kind] or default_model_directory(kind)


def backend_status():
    models = {}
    library = None
    for kind in model_directories:
        directory = model_directory(kind)
        extensions = MODEL_FORMATS[kind].extensions
        entry = {"directory": str(directory), "files": [], "error": None}
        try:
            entry["files"] = scan_models(directory, extensions)
        except (ValueError, OSError, RuntimeError) as exc:
            entry["error"] = str(exc)
        if kind in {"pytorch", "load_upscale_model"}:
            # Keep custom directories first, with an explicit library path for collisions.
            try:
                if library is None:
                    data = model_paths.read_settings()
                    library = model_paths.list_models("upscale_models", extensions, data=data)
                local = set(entry["files"])
                for name in library:
                    if name not in local:
                        entry["files"].append(name if "/" not in name else "upscale_models/" + name)
                    elif model_paths.resolve_model("upscale_models", name, data=data) != (directory / name).resolve():
                        entry["files"].append("upscale_models/" + name)
            except (ValueError, OSError, RuntimeError) as exc:
                entry["error"] = str(exc)
        models[kind] = entry
    return {"rust": curve_native is not None, "models": models}


def save_models_directory(kind, value):
    if value is None:
        directory = None
    else:
        if not isinstance(value, str) or not value.strip().strip('"'):
            raise ValueError("Enter the full path to the model directory.")
        directory = Path(value.strip().strip('"')).expanduser()
        if not directory.is_absolute():
            raise ValueError("Enter an absolute directory path.")
    scan_models(directory or default_model_directory(kind), MODEL_FORMATS[kind].extensions)
    with RUN_LOCK:
        directories = {**model_directories, kind: directory}
        SETTINGS.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=SETTINGS.parent, delete=False) as temporary:
            temp_path = Path(temporary.name)
        try:
            saved = {spec.settings_key: str(directories[engine]) if directories[engine] else None
                     for engine, spec in MODEL_FORMATS.items()}
            temp_path.write_text(json.dumps(saved, indent=2), encoding="utf-8")
            temp_path.replace(SETTINGS)
        finally:
            temp_path.unlink(missing_ok=True)
        if model_directories[kind] != directory:
            MODEL_FORMATS[kind].clear_cache()
        model_directories[kind] = directory
        return backend_status()


DEPTH_PICKERS = {
    "depth_anything_v2": "Depth Anything V2",
    "depth_anything_3": "Depth Anything 3",
    "video_depth_anything": "Video Depth Anything",
}


def depth_weights(kind, pick):
    from nodes.depth_anything.checkpoints import SUFFIXES, directories, listing, selection

    if not isinstance(kind, str) or kind not in DEPTH_PICKERS:
        raise ValueError("Invalid depth model family.")
    saved = media_start(kind, None)
    if not pick:
        return {"models": listing(kind, saved)}
    initial = saved or next((p for p in directories(kind) if p.is_dir()), None)
    chosen, order = run_picker(initial or model_paths.preferred_directory("diffusion_models"),
                               f"Choose {DEPTH_PICKERS[kind]} weights", "depth", SUFFIXES)
    if not chosen:
        return {"path": None}
    file = Path(chosen)
    if not file.is_file() or file.suffix.lower() not in SUFFIXES:
        raise ValueError("Choose .safetensors, .pth or .pt weights.")
    result = selection(file)
    remember_media_directory(kind, file.parent, order)
    return {"path": result}


def media_directories():
    try:
        data = json.loads(MEDIA_DIRS.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError, RecursionError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {key: data[key] for key in ("image", "audio", "video", *DEPTH_PICKERS)
            if isinstance(data.get(key), str) and data[key] and "\0" not in data[key]}


def media_start(kind, default):
    try:
        saved = media_directories().get(kind)
    except OSError:
        return default
    if saved:
        directory = Path(saved)
        try:
            if directory.is_absolute() and directory.is_dir():
                return directory
        except (OSError, ValueError):
            pass
    return default


def remember_media_directory(kind, directory, order):
    # Keep local preferences independent of workflow files and model settings.
    with MEDIA_DIRS_LOCK:
        # A slow copy must not undo a later successful choice, even of the same folder.
        if order <= MEDIA_LAST_SUCCESS.get(kind, 0):
            return
        MEDIA_LAST_SUCCESS[kind] = order
        try:
            # A transient read error must never turn into a write of an empty history.
            paths = media_directories()
            if paths.get(kind) == str(directory):
                return
            paths[kind] = str(directory)
            MEDIA_DIRS.parent.mkdir(parents=True, exist_ok=True)
            temp = None
            try:
                with NamedTemporaryFile(dir=MEDIA_DIRS.parent, delete=False) as file:
                    temp = Path(file.name)
                    file.write(json.dumps(paths).encode("utf-8"))
                temp.replace(MEDIA_DIRS)
            finally:
                if temp is not None:
                    temp.unlink(missing_ok=True)
        except OSError as exc:
            log.warning("Could not save the last %s folder · %s", kind, exc)


def pick_directory(initial, title, mode="directory"):
    return run_picker(initial, title, mode)[0]


def run_picker(initial, title, mode, extensions=()):
    if not PICKER_LOCK.acquire(blocking=False):
        raise ValueError("A file picker is already open.")
    try:
        command = [sys.executable, str(APP_ROOT / "pick_directory.py"), str(initial), title, mode]
        if extensions:
            command.append(" ".join("*" + ext for ext in extensions))
        result = subprocess.run(command, capture_output=True, text=True,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if result.returncode:
            raise ValueError("The native picker is unavailable.")
        # Assign the order while the dialog lock is still held. File I/O stays outside.
        return json.loads(result.stdout), next(MEDIA_SELECTIONS)
    finally:
        PICKER_LOCK.release()


def pick_media(kind, video_filter=None):
    extensions = AUDIO_EXTENSIONS if kind == "audio" else ()
    if kind == "video":
        extensions = VIDEO_EXTENSIONS
        if video_filter is not None:
            requested = {ext.strip().lower() for ext in video_filter.split(",")}
            if not requested.issubset(VIDEO_EXTENSIONS):
                raise ValueError("Invalid video format filter.")
            extensions = tuple(ext for ext in VIDEO_EXTENSIONS if ext in requested)
    selected, order = run_picker(media_start(kind, Path.home()), "Open " + kind.title(), kind, extensions)
    if not selected:
        return {}
    path = Path(selected)
    if not path.is_file():
        raise ValueError("Choose an existing file.")
    if kind == "image":
        with path.open("rb") as source:
            raw = source.read(MAX_IMAGE_UPLOAD + 1)
        if not 0 < len(raw) <= MAX_IMAGE_UPLOAD:
            raise ValueError("Image uploads are limited to 160 MiB.")
        result = {**store_asset(raw), "directory": str(path.parent)}
    else:
        audio = kind == "audio"
        if path.suffix.lower() not in extensions:
            raise ValueError(f"Choose a supported {kind} file.")
        with path.open("rb") as source:
            length = os.fstat(source.fileno()).st_size
            if not 0 < length <= (MAX_AUDIO_UPLOAD if audio else MAX_UPLOAD):
                raise ValueError("Audio uploads are limited to 256 MB." if audio else "File size is limited to 32 MB.")
            result = {"key": save_upload_stream(source, length, path.name)}
    remember_media_directory(kind, path.parent, order)
    return {**result, "label": path.name}


def model_path(kind, name):
    spec = MODEL_FORMATS[kind]
    if kind in {"pytorch", "load_upscale_model"} and isinstance(name, str) and Path(name).suffix.lower() in spec.extensions:
        relative = name.removeprefix("upscale_models/")
        if relative != name or (Path(name).name == name and not (model_directory(kind) / name).is_file()):
            if not Path(relative).expanduser().anchor and ".." not in Path(relative).parts:
                candidate = model_paths.resolve_model("upscale_models", relative)
                if candidate.is_file() and any(candidate.is_relative_to(root) for root in model_paths.roots("upscale_models")):
                    return candidate
    if not isinstance(name, str) or Path(name).name != name or Path(name).suffix.lower() not in spec.extensions:
        raise ValueError(f"Select a compatible file in the {spec.name} node properties.")
    directory = model_directory(kind).resolve()
    path = (directory / name).resolve()
    if path.parent != directory or not path.is_file():
        raise ValueError(f"File {name} was not found in the selected {spec.name} directory.")
    return path


MODEL_DOWNLOADS.engine_types = tuple(MODEL_FORMATS)
MODEL_DOWNLOADS.engine_path = model_path
for loader in (*MODEL_DOWNLOADS.workflow_fields(), "model_only_lora_stack"):
    if loader in NODE_DESCRIPTIONS:
        NODE_DESCRIPTIONS[loader]["modelLoader"] = True


def node_type(node):
    kind = node.get("type")
    if isinstance(kind, str) and kind.startswith("resize_") and kind not in CATALOG:
        # Previously exported percentage/absolute resize nodes retain these six control IDs.
        params = node.get("params")
        if isinstance(params, dict) and set(CATALOG["resize_advanced"].fields) <= params.keys():
            return "resize_advanced"
    return kind


def cluster_widgets(children, entries, prefix):
    """Find the controls driven by each input on the current inner canvas."""
    matches = {}
    if not entries:
        return matches
    for node in children:
        if node["type"] == "cluster_input":
            continue
        definition = node["_definition"]
        fields = definition.describe()["fields"]
        values = node.get("values", {}) if node["type"] == "cluster" else node.get("params", {})
        for key, link in node["inputs"].items():
            source, port = connection(link)
            if not isinstance(source, str) or not source.startswith(prefix) or port != "out":
                continue
            entry = source[len(prefix):]
            field = fields.get(key)
            if (entry in entries and field and field["kind"] in CLUSTER_WIDGETS and not field.get("password")
                    and entries[entry][1] in ("any", field["kind"])):
                matches.setdefault(entry, []).append({**field, "default": values.get(key, field["default"])})
    return matches


def index_workflow(workflow, *, allow_missing=False):
    indexed = {}

    def collect(graph, prefix="", owner=None, disabled=False):
        if not isinstance(graph, dict) or graph.get("version") != 1:
            raise ValueError("Invalid workflow format.")
        if prefix.count("/") > 8:
            raise ValueError("Workflows support up to eight nested cluster levels.")
        nodes = graph.get("nodes")
        if not isinstance(nodes, list) or len(nodes) > 100:
            raise ValueError("Each canvas supports up to 100 nodes.")
        frames = graph.get("groups", [])
        if not isinstance(frames, list) or len(frames) > 100 or any(not isinstance(frame, dict) for frame in frames):
            raise ValueError("Invalid group frames.")
        regions = []
        for frame in frames:
            if frame.get("bypassed") is not True:
                continue
            bounds = tuple(frame.get(key) for key in ("x", "y", "width", "height"))
            if any(type(value) not in (int, float) or not isfinite(value) for value in bounds):
                raise ValueError("Invalid frame coordinates.")
            regions.append(bounds)
        ports = {"cluster_input": {}, "cluster_output": {}}
        local = []
        for node in nodes:
            if not isinstance(node, dict):
                raise ValueError("Invalid node.")
            short_id = node.get("id")
            if not isinstance(short_id, str) or not IDENTIFIER.fullmatch(short_id) or prefix + short_id in indexed:
                raise ValueError("Invalid or duplicate node ID.")
            kind, mode = node_type(node), node.get("mode")
            params, links = node.get("params", {}), node.get("inputs", {})
            if (not isinstance(kind, str) or not IDENTIFIER.fullmatch(kind) or mode not in (None, "mute", "bypass")
                    or not isinstance(params, dict) or not isinstance(links, dict)):
                raise ValueError("Invalid node or parameters.")
            node_id = prefix + short_id
            x, y = node.get("x"), node.get("y")
            if kind not in CLUSTER_PORTS and mode is None and type(x) in (int, float) and type(y) in (int, float):
                if any(left <= x < left + width and top <= y < top + height for left, top, width, height in regions):
                    mode = "bypass"
            definition = CATALOG.get(kind)
            if definition is None:
                if not allow_missing:
                    raise ValueError(f"Node missing: {kind}. Install or enable its pack and restart SpaghUI.")
                # Validation only: never registered in CATALOG or used for execution.
                definition = Node(kind, "?", "Unavailable", None,
                                  ports=tuple((key, key) for key in links), outputs=())
            qualified = {}
            for port, reference in links.items():
                source, output = connection(reference)
                if isinstance(source, str) and IDENTIFIER.fullmatch(source) and isinstance(output, str):
                    qualified[port] = {"node": prefix + source, "port": output}
            if kind in CLUSTER_PORTS:
                if owner is None:
                    raise ValueError("Cluster ports belong to an internal workflow.")
                name = params.get("name", definition.fields["name"]["default"])
                data_type = params.get("kind", "any")
                if (not isinstance(name, str) or not name.strip() or len(name) > 80 or
                        not isinstance(data_type, str) or data_type not in CLUSTER_KINDS):
                    raise ValueError("Invalid cluster port name or type.")
                ports[kind][short_id] = (name, data_type)
                definition = replace(definition, port_types={"value": data_type}, output_types={"out": data_type})
                if kind == "cluster_input":
                    qualified = {"value": owner["inputs"].get(short_id)}
            item = {**node, "id": node_id, "type": kind, "mode": mode, "inputs": qualified,
                    "_scope": prefix, "_disabled": disabled, "_definition": definition, "_outputs": {}}
            indexed[node_id] = item
            local.append(item)
        for item in local:
            if item["type"] != "cluster":
                continue
            title = item.get("params", {}).get("title", "Cluster")
            if not isinstance(title, str) or not title.strip() or len(title) > 100:
                raise ValueError("Invalid cluster name.")
            values = item.get("values", {})
            if not isinstance(values, dict):
                raise ValueError("Invalid cluster settings.")
            prefix_inner = item["id"] + "/"
            boundary, children = collect(item.get("graph"), prefix_inner, item, disabled or item["mode"] is not None)
            inputs, outputs = boundary["cluster_input"], boundary["cluster_output"]
            widgets = cluster_widgets(children, inputs, prefix_inner)
            item["_definition"] = replace(
                item["_definition"], name=title,
                ports=tuple((port, name) for port, (name, _) in inputs.items()),
                port_types={port: kind for port, (_, kind) in inputs.items()},
                outputs=tuple((port, name) for port, (name, _) in outputs.items()),
                output_types={port: kind for port, (_, kind) in outputs.items()},
                fields={key: specs[0] for key, specs in widgets.items()},
            )
            item["_outputs"] = {port: item["id"] + "/" + port for port in outputs}
            for key, specs in widgets.items():
                field = specs[0]
                value = values.get(key)
                if value is None and all(spec["default"] == field["default"] for spec in specs):
                    value = field["default"]
                if value is not None:
                    entry = indexed[prefix_inner + key]
                    entry["_fallback"] = (field, value)
        return ports, local

    collect(workflow)
    buses = {}
    muted_buses = {}
    for node in indexed.values():
        if node["type"] == "secret_bus_set":
            name = node.get("params", {}).get("name", "message")
            if node.get("mode") == "mute":
                if isinstance(name, str) and name.strip():
                    muted_buses.setdefault((node["_scope"], name), node["id"])
                continue
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Renseigne le nom de la variable texte.")
            key = (node["_scope"], name)
            if key in buses:
                raise ValueError(f"The “{name}” bus has more than one sender.")
            buses[key] = node["id"]
    for node in indexed.values():
        if node["type"] == "secret_bus_get":
            name = node.get("params", {}).get("name", "message")
            if not isinstance(name, str):
                raise ValueError("Invalid text bus name.")
            key = (node["_scope"], name)
            node["inputs"] = {"value": buses.get(key, muted_buses.get(key))}
    return indexed


def connection(reference):
    if isinstance(reference, str):
        return reference, "out"
    if isinstance(reference, dict):
        return reference.get("node"), reference.get("port")
    return None, None


def prepare_node_parameters(graph):
    """Advance package-owned queue controls in the actual workflow snapshot."""
    updates = {}
    def visit(canvas, prefix=""):
        for node in canvas["nodes"]:
            key = prefix + node["id"]
            definition = CATALOG[node["type"]]
            if definition.prepare_queue:
                defaults = {name: spec["default"] for name, spec in definition.describe()["fields"].items()}
                changes = definition.prepare_queue({**defaults, **node.get("params", {})})
                if not isinstance(changes, dict) or set(changes) - definition.fields.keys():
                    raise ValueError("Invalid package queue parameters.")
                json.dumps(changes, allow_nan=False)
                node.setdefault("params", {}).update(changes)
                updates[key] = changes
            if node["type"] == "cluster":
                visit(node["graph"], key + "/")
    visit(graph)
    return updates


def validate_acyclic(indexed):
    active, finished = set(), set()

    def visit(node_id, output=None):
        node = indexed[node_id]
        cluster = node["type"] == "cluster" and node["mode"] != "bypass"
        if cluster and output is None:
            for port in node["_outputs"]:
                visit(node_id, port)
            return
        key = (node_id, output if cluster else None)
        if key in active:
            raise ValueError("Le graphe contient une boucle.")
        if key in finished:
            return
        active.add(key)
        if cluster:
            inner = node["_outputs"].get(output)
            if inner is not None:
                visit(inner, "out")
        else:
            for port, _ in node["_definition"].ports:
                source, output = connection(node["inputs"].get(port))
                if isinstance(source, str) and source in indexed:
                    visit(source, output)
        active.remove(key)
        finished.add(key)

    for node_id in indexed:
        visit(node_id)


def evaluate(workflow, target, output=None, *, checkpoint=None, execution_number=1, multiple=False,
             skip_inactive=False, indexed=None, seed_updates=None, queued_seeds=None, on_step=None, on_progress=None,
             on_item=None, on_batch=None, on_value=None, on_editor_result=None, controls_only=False, preview_only=False):
    if indexed is None:
        indexed = index_workflow(workflow)
    validate_acyclic(indexed)
    completed, timings = {}, []
    bypassed = {}
    scope = uuid4().hex

    @lru_cache(maxsize=1)
    def cache_namespace():
        return preview_cache.namespace(workflow)

    @lru_cache(maxsize=1)
    def embedded_workflow():
        return public_workflow(workflow, {**(queued_seeds or {}), **(seed_updates or {})})

    @lru_cache(maxsize=1)
    def parameter_signature():
        return hashlib.sha256(json.dumps([
            (node_id, node["type"], node.get("params", {}), node.get("inputs", {}))
            for node_id, node in indexed.items()
        ], sort_keys=True).encode()).hexdigest()

    def read_parameter(prefix, alias, field):
        node = indexed.get(prefix + alias)
        if node is None:
            matches = [node for node in indexed.values() if node["_scope"] == prefix and node["type"] == alias]
            if len(matches) != 1:
                raise ValueError(f"The node name “{alias}” must identify a single node in the workflow.")
            node, = matches
        spec = node["_definition"].describe()["fields"].get(field)
        if not spec or spec["kind"] not in {"number", "boolean"}:
            raise ValueError(f"Number or boolean setting not found · {alias}.{field}")
        if node.get("inputs", {}).get(field) is not None:
            raise ValueError(f"Connect the value to an expression variable · {alias}.{field} is already connected.")
        value = node.get("params", {}).get(field, spec["default"])
        return _argument({"optional": False, **spec}, value)

    def resolve_input(node_id, definition, port, reference):
        if reference is None and port in definition.optional_ports:
            return None, None
        source_id, source_port = connection(reference)
        if not isinstance(source_id, str) or source_id not in indexed:
            raise ValueError(f"{english_label(definition.name)} [{node_id}] · Connect the {english_label(dict(definition.ports)[port])} input.")
        source_node = indexed[source_id]
        source = source_node["_definition"]
        if (source.terminal or source_node["type"] == "cluster_output" or
                not isinstance(source_port, str) or source_port not in dict(source.outputs)):
            raise ValueError(f"{english_label(definition.name)} [{node_id}] · Output port not found.")
        accepted = definition.accepted_port_types.get(port, (definition.port_types.get(port, "image"),))
        source_type = source.output_types.get(source_port, "image")
        if source_type != "any" and "any" not in accepted and source_type not in accepted:
            raise ValueError(f"{english_label(definition.name)} [{node_id}] · Incompatible port types.")
        try:
            key, value = fetch_output(source_id, source_port)
        except InactiveOutput:
            if port in definition.optional_ports:
                return None, None
            raise
        if value is None and port not in definition.optional_ports:
            raise ValueError(f"{english_label(definition.name)} [{node_id}] · The connected output contains no value.")
        if source_type == "any" and "any" not in accepted:
            value = check_type(value, accepted)
        return (key, source_port), value

    def fetch_output(node_id, port):
        node = indexed[node_id]
        definition = node["_definition"]
        if node.get("mode") == "mute":
            raise InactiveOutput(f"{english_label(definition.name)} is disabled.")
        if node["type"] == "cluster_input" and not node["inputs"].get("value"):
            if node.get("_fallback") is not None:
                spec, value = node["_fallback"]
                value = _argument({"optional": False, **spec}, value)
                if spec["kind"] == "color":
                    value = color_value(value)
                return ("cluster-value", node_id, value), value
            raise InactiveOutput(f"Cluster input “{node.get('params', {}).get('name', 'Input')}” is unconnected.")
        if node.get("mode") != "bypass":
            if node["type"] == "cluster":
                return fetch_output(node["_outputs"][port], "out")
            key, outputs = visit(node_id)
            return key, resolve_output(outputs[port])
        slot = (node_id, port)
        if slot in bypassed:
            return bypassed[slot]
        expected = definition.output_types.get(port, "image")
        candidates = sorted(definition.ports, key=lambda entry: entry[0] != port)
        for input_port, _ in candidates:
            source = node.get("inputs", {}).get(input_port)
            source_id, source_port = connection(source)
            if not isinstance(source_id, str) or source_id not in indexed or not isinstance(source_port, str):
                continue
            source_type = indexed[source_id]["_definition"].output_types.get(source_port, "image")
            if expected != "any" and source_type not in (expected, "any"):
                continue
            try:
                key, value = resolve_input(node_id, definition, input_port, source)
            except InactiveOutput:
                continue
            if value is None or (expected != "any" and not isinstance(value, Series) and kind_of(value) != expected):
                continue
            if expected != "any" and isinstance(value, Series):
                value = check_type(value, (expected,))
            bypassed[slot] = (("bypass", key), value)
            return bypassed[slot]
        raise InactiveOutput(f"{english_label(definition.name)} is bypassed and has no compatible input for this output.")

    def visit(node_id):
        global CACHE_BYTES
        if node_id in completed:
            return completed[node_id]

        node = indexed[node_id]
        kind = node["type"]
        definition = node["_definition"]
        params = node.get("params", {})
        links = node.get("inputs", {})
        inputs = {}
        name = english_label(definition.name)

        def progress(fraction=0):
            if on_progress:
                on_progress(node_id, name, fraction)

        def check_node():
            if checkpoint:
                checkpoint(node_id)

        check_node.report = progress
        if kind == "random_number" and seed_updates is not None and not links.get("seed"):
            from nodes.random_number import next_seed

            fields = definition.fields
            mode = _argument(fields["seed_mode"], params.get("seed_mode", fields["seed_mode"]["default"]))
            if mode != "fixed":
                seed = _argument(fields["seed"], params.get("seed", fields["seed"]["default"]))
                seed = next_seed(seed, mode)
                seed_updates[node_id] = seed
                params = {**params, "seed": seed}
        if kind == "seed" and node_id in (queued_seeds or {}):
            seed = queued_seeds[node_id]
            if seed_updates is not None:
                seed_updates[node_id] = seed
            params = {**params, "seed": seed}

        def get_input(port):
            if port not in inputs:
                inputs[port] = resolve_input(node_id, definition, port, links.get(port))
            return inputs[port]

        for port, _ in definition.ports:
            if port not in definition.lazy_ports:
                get_input(port)
        progress()
        check_node()
        step = {"id": node_id, "ms": 0, "cached": False}

        def calculate(model_args, length=None, index=None):
            lazy_ms = 0

            def read_value(port):
                value = get_input(port)[1]
                if isinstance(value, Series) and index is not None:
                    if value.length != length:
                        raise ValueError("Connected sequences must have the same length.")
                    value = value.item(index)
                if isinstance(value, Image.Image):
                    if not definition.preserve_color_model and definition.port_types.get(port, "image") == "image":
                        value = display_image(value)
                    if not definition.preserve_mode and value.mode != "RGBA":
                        value = value.convert("RGBA")
                return value

            def read_lazy(port):
                nonlocal lazy_ms
                beginning = perf_counter()
                try:
                    value = read_value(port)
                    progress()
                    check_node()
                    return value
                finally:
                    lazy_ms += (perf_counter() - beginning) * 1000

            progress()
            check_node()
            started = perf_counter()
            try:
                def argument(port):
                    return (lambda: read_lazy(port)) if port in definition.lazy_ports else read_value(port)

                if controls_only and not definition.control_provider:
                    raise ValueError("Run this upstream node once before resolving its controls.")
                if preview_only and not (definition.control_provider or definition.preview_provider):
                    raise ValueError("Run the upstream image nodes once to cache this editor input.")
                values = [argument(port) for port, _ in definition.ports]
                context = model_args.get("node_context")
                if context is not None and on_editor_result:
                    context.ui = None
                result = definition.process(params, *values, **model_args)
                outputs = result if isinstance(result, dict) else {"out": result}
                if context is not None and on_editor_result and context.ui:
                    on_editor_result(node_id, context, outputs)
                if index is not None and any(isinstance(value, Series) for value in outputs.values()):
                    raise ValueError("A sequence cannot produce another sequence.")
                if any(isinstance(value, Image.Image) and value.width * value.height > imaging.MAX_IMAGE_PIXELS
                       for value in outputs.values()):
                    raise ValueError("Output exceeds 40.96 megapixels.")
                if kind == "output":
                    preview = outputs["out"]
                    if isinstance(preview, Series) and on_item is not None:
                        pass
                    elif isinstance(preview, Series):
                        outputs["out"] = preview_cache.save_batch(
                            cache_namespace(), node_id, preview, preview.length, embedded_workflow(),
                            (lambda: checkpoint(node_id)) if checkpoint else (lambda: None),
                        )
                    else:
                        preview_cache.save(cache_namespace(), node_id, preview, workflow=embedded_workflow())
            except InactiveOutput:
                raise
            except (ValueError, RuntimeError, OSError, OverflowError, ZeroDivisionError) as exc:
                raise ValueError(f"{kind} [{node_id}] · {exc}") from exc
            step["ms"] += max(0.0, (perf_counter() - started) * 1000 - lazy_ms)
            if index is not None and on_step:
                on_step(name, step)
            if checkpoint:
                checkpoint()
            return outputs

        try:
            model_args = {}
            identity = None
            if definition.models:
                path = model_path(kind, params.get("engine"))
                stat = path.stat()
                fingerprint = (stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)
                model_args["model"] = (path, fingerprint)
                identity = (str(path), fingerprint)
            if definition.uses_execution_number:
                model_args["execution_number"] = execution_number
            if definition.uses_checkpoint:
                model_args["checkpoint"] = check_node
            if kind == "auto_cached_preview":
                model_args["read_preview"] = lambda: preview_cache.load(cache_namespace(), node_id)
                model_args["preview_only"] = preview_only
                model_args["write_preview"] = (lambda image, mask: None) if preview_only else lambda image, mask: preview_cache.save(
                    cache_namespace(), node_id, image, mask, embedded_workflow())
            if definition.uses_node_context:
                model_args["node_context"] = node_extensions.EditorContext(cache_namespace(), node_id)
            if definition.reads_parameters:
                model_args["read_parameter"] = lambda alias, field: read_parameter(node["_scope"], alias, field)
            lengths = {value.length for _, value in inputs.values() if isinstance(value, Series)}
            if len(lengths) > 1 and not definition.collects:
                raise ValueError("Connected sequences must have the same length.")
            volatile = definition.volatile(params) if callable(definition.volatile) else definition.volatile
            dynamic = bool(lengths or definition.lazy_ports or volatile)
            key_data = (kind, params, [(port, item[0]) for port, item in inputs.items()], identity,
                        model_args.get("execution_number"),
                        (cache_namespace(), node_id) if definition.uses_node_context else None,
                        # Lazy inputs may still be unresolved. Downstream cache keys must
                        # distinguish dynamic nodes even within a single run.
                        (scope, node_id) if dynamic else None,
                        parameter_signature() if definition.reads_parameters else None)
            key = hashlib.sha256(json.dumps(key_data, sort_keys=True).encode()).hexdigest()
        except (ValueError, RuntimeError, OSError, OverflowError) as exc:
            raise ValueError(f"{kind} [{node_id}] · {exc}") from exc

        mapped = bool(lengths and not definition.collects)
        cached = CACHE.get(key)
        if cached is not None:
            outputs, _ = cached
            if not (controls_only or preview_only):
                CACHE.move_to_end(key)
            step["cached"] = True
        elif mapped:
            length = lengths.pop()
            maxsize = None if kind == "super_saver" and on_item is None else 1
            one = lru_cache(maxsize=maxsize)(lambda index: calculate(model_args, length, index))
            outputs = {port: Series(length, lambda index, port=port: resolve_output(one(index)[port]))
                       for port, _ in definition.outputs}
        else:
            outputs = calculate(model_args)
            if not (controls_only or preview_only) and not definition.terminal and not dynamic and not any(isinstance(value, Series) for value in outputs.values()):
                size = sum(value.width * value.height * (len(value.getbands()) + (CMYK_ALPHA in value.info))
                           if isinstance(value, Image.Image)
                           else value.samples.nbytes if isinstance(value, Audio)
                           else value.table.nbytes if isinstance(value, Lut3D)
                           else len(value) * 4 if isinstance(value, str) else 512 for value in outputs.values())
                if size <= CACHE_LIMIT:
                    while CACHE_BYTES + size > CACHE_LIMIT:
                        _, (_, evicted) = CACHE.popitem(last=False)
                        CACHE_BYTES -= evicted
                    CACHE[key] = outputs, size
                    CACHE_BYTES += size
        completed[node_id] = key, outputs
        timings.append(step)
        if on_step and not (on_item is not None and mapped):
            on_step(name, step)
        if checkpoint:
            checkpoint()
        return completed[node_id]

    def result(node_id, port):
        if not isinstance(node_id, str) or node_id not in indexed:
            raise ValueError("Target node not found.")
        definition = indexed[node_id]["_definition"]
        if not definition.outputs:
            raise ValueError("This node has no runnable output.")
        if port is None:
            port = definition.outputs[0][0]
        if not isinstance(port, str) or port not in dict(definition.outputs):
            raise ValueError("Output port not found.")
        return fetch_output(node_id, port)[1]

    if multiple:
        values = {}
        inactive = None
        # Display nodes first: their value can be shown while the other targets compute.
        for node_id in sorted(target, key=lambda node_id: indexed.get(node_id, {}).get("_definition") is None
                              or indexed[node_id]["_definition"].editor != "display"):
            try:
                values[node_id] = result(node_id, output)
            except InactiveOutput as exc:
                if not skip_inactive:
                    raise
                inactive = exc
                continue
            if on_value:
                on_value(node_id, values[node_id])
        values = {node_id: values[node_id] for node_id in target if node_id in values}
        if not values and inactive is not None:
            raise inactive
        if on_item is not None:
            streams = {
                node_id for node_id, value in values.items() if isinstance(value, Series) and (
                    indexed[node_id]["_definition"].output_types.get(
                        output or indexed[node_id]["_definition"].outputs[0][0], "image") in {"image", "comparison"}
                    or indexed[node_id]["type"] == "super_saver")
            }
            lengths = {node_id: value.length if node_id in streams else 1 for node_id, value in values.items()}
            total = max(lengths.values(), default=0)
            last = {node_id: value for node_id, value in values.items() if lengths[node_id] == 0}
            if last:
                on_item(last, 0, lengths)
            for index in range(total):
                if checkpoint:
                    checkpoint()
                if on_batch:
                    on_batch(index, total)
                current = {}
                for node_id, value in values.items():
                    if index >= lengths[node_id]:
                        continue
                    try:
                        current[node_id] = value.item(index) if node_id in streams else value
                    except InactiveOutput:
                        if not skip_inactive:
                            raise
                on_item(current, index, lengths)
                last.update(current)
            values = last
        return values, timings
    return result(target, output), timings


def resolve_node_parameters(workflow, target, names):
    indexed = index_workflow(workflow)
    validate_acyclic(indexed)
    if not isinstance(target, str) or target not in indexed:
        raise ValueError("Node not found.")
    if (not isinstance(names, list) or not 1 <= len(names) <= 32 or
            any(not isinstance(key, str) for key in names) or len(set(names)) != len(names)):
        raise ValueError("Choose 1 to 32 node fields.")
    node = indexed[target]
    original = node["_definition"]
    fields = original.describe()["fields"]
    if any(not isinstance(key, str) or key not in fields or
           fields[key]["kind"] not in {"number", "text", "boolean", "color", "select"} for key in names):
        raise ValueError("A requested field cannot be resolved.")
    ports = tuple((key, label) for key, label in original.ports if key in names)
    def read(params, *values):
        connected = dict(zip((key for key, _ in ports), values, strict=True))
        result = {key: _argument(fields[key], connected.get(key) if connected.get(key) is not None
                                 else params.get(key, fields[key]["default"])) for key in names}
        return {"out": json.dumps(result, ensure_ascii=False, allow_nan=False)}
    node["_definition"] = replace(original, process=read, ports=ports,
        fields={key: original.fields[key] for key in names},
        outputs=(("out", "Parameters"),), output_types={"out": "text"},
        models=None, uses_checkpoint=False, uses_node_context=False,
        uses_execution_number=False, reads_parameters=False, lazy_ports=frozenset(),
        terminal=False, run_target=False, collects=False, volatile=True, control_provider=True)
    value, _ = evaluate(workflow, target, indexed=indexed, controls_only=True)
    if not isinstance(value, str):
        raise ValueError("Connected controls must provide a single value.")
    return json.loads(value)


def resolve_editor_inputs(workflow, target):
    from PIL import ImageOps

    indexed = index_workflow(workflow)
    validate_acyclic(indexed)
    if not isinstance(target, str) or target not in indexed:
        raise ValueError("Node not found.")
    node = indexed[target]
    original = node["_definition"]
    ports = tuple((key, label) for key, label in original.ports
                  if original.port_types.get(key, "image") == "image" and key in node["inputs"])
    if not ports:
        return {"inputs": {}, "images": {}, "ui": {}}
    context = node_extensions.EditorContext(preview_cache.namespace(workflow), target)
    hook = getattr(NODE_PACKAGES[node["type"]], "EDITOR_INPUTS", {}).get(node["type"])
    def read(params, *values):
        images = {}
        for (key, _), value in zip(ports, values, strict=True):
            if isinstance(value, Series):
                value = value.item(0) if value.length else None
            if value is not None and not isinstance(value, Image.Image):
                raise ValueError("The editor input must be an image.")
            images[key] = value
        if hook:
            images = hook(images)
        for key, image in images.items():
            if image is None:
                continue
            image = display_image(image)
            context.inputs[key] = context.image(image, "input_" + key)
        context.params = params
        context.save({"editor_input_snapshot": True})
        return {"out": json.dumps({"inputs": context.inputs, "images": context.images, "params": params,
                                  "ui": {"editor_input_snapshot": True}})}
    node["_definition"] = replace(original, process=read, ports=ports, fields={},
        outputs=(("out", "Editor input"),), output_types={"out": "text"}, models=None,
        uses_checkpoint=False, uses_node_context=False, uses_execution_number=False,
        reads_parameters=False, lazy_ports=frozenset(), terminal=False, run_target=False,
        collects=True, volatile=True, control_provider=True, preview_provider=True)
    value, _ = evaluate(workflow, target, indexed=indexed, preview_only=True)
    return json.loads(value)


def result_payload(value, preview, *, comparison_files=False, workflow=None):
    if isinstance(value, preview_cache.BatchPreview):
        if value.first is None:
            return "application/json; charset=utf-8", b'{"value":"The image batch is empty."}', {"X-Series-Length": "0"}
        content_type, body, headers = result_payload(value.first, preview, workflow=workflow)
        headers["X-Series-Length"] = str(value.length)
        if value.revision:
            headers["X-Preview-Revision"] = value.revision
        return content_type, body, headers
    if isinstance(value, ImageComparison):
        if comparison_files:
            boundary = f"orion-{uuid4().hex}"
            parts = []
            for name, image in (("a", value.a), ("b", value.b)):
                header = (f"--{boundary}\r\n"
                          f'Content-Disposition: form-data; name="{name}"; filename="{name}.png"\r\n'
                          "Content-Type: image/png\r\n\r\n")
                parts.extend((header.encode("ascii"), imaging.png(image, workflow), b"\r\n"))
            parts.append(f"--{boundary}--\r\n".encode("ascii"))
            return f"multipart/form-data; boundary={boundary}", b"".join(parts), {}
        from base64 import b64encode

        images = [b64encode(imaging.png(image, workflow)).decode("ascii") for image in (value.a, value.b)]
        return "application/json; charset=utf-8", json.dumps({"comparison": images}).encode(), {}
    if isinstance(value, Series):
        sample = value.item(0) if value.length else None
        if isinstance(sample, (Image.Image, ImageComparison, Audio)):
            content_type, body, headers = result_payload(sample, preview, comparison_files=comparison_files,
                                                         workflow=workflow)
            return content_type, body, {**headers, "X-Series-Length": str(value.length)}
        items = [sample, *(value.item(index) for index in range(1, min(value.length, 100)))] if value.length else []
        return "application/json; charset=utf-8", json.dumps(
            {"value": [json_value(item) for item in items], "total": value.length}, allow_nan=False
        ).encode(), {"X-Series-Length": str(value.length)}
    if isinstance(value, Image.Image):
        width, height = value.size
        model = model_of(value)
        value = display_image(value)
        if preview:
            value = value.copy()
            value.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
        headers = {"X-Image-Size": f"{width} x {height}"}
        if model:
            headers["X-Color-Model"] = model
        return "image/png", imaging.png(value, workflow), headers
    if isinstance(value, Audio):
        return "audio/wav", value.wav(), {"X-Audio-Info": f"{value.rate} Hz / {value.samples.shape[1] / value.rate:.2f} s"}
    return "application/json; charset=utf-8", json.dumps({"value": json_value(value)}, allow_nan=False).encode(), {}


def planned_nodes(indexed, targets, output):
    seen, counted = set(), set()
    selected_port = output if isinstance(output, str) else None
    pending = [(target, selected_port) for target in targets if isinstance(target, str)]
    while pending:
        node_id, port = pending.pop()
        if (node_id, port) in seen or node_id not in indexed:
            continue
        seen.add((node_id, port))
        node = indexed[node_id]
        if node["mode"] == "mute":
            continue
        if node["mode"] != "bypass" and node["type"] == "cluster":
            internal = node["_outputs"]
            output = internal.get(port) if port else next(iter(internal.values()), None)
            if output is not None:
                pending.append((output, "out"))
            continue
        if node["mode"] != "bypass" and not (node["type"] == "cluster_input" and not node["inputs"].get("value")):
            counted.add(node_id)
        pending.extend(connection(link) for link in node["inputs"].values() if link)
    return len(counted)


def execute_run(run, payload):
    started = perf_counter()
    job = run.id[:8]
    log.info("Job %s started · %s", job, run.label)

    def report_step(name, entry):
        run.complete_node(entry["id"])
        duration = "cached" if entry["cached"] else f"{entry['ms']:.1f} ms"
        log.info("Job %s · %s [%s] · %s", job, name, entry["id"], duration)

    try:
        with RUN_LOCK:
            run.checkpoint()
            workflow = payload.get("workflow")
            indexed = index_workflow(workflow)
            all_outputs = payload.get("all") is True
            scope = payload.get("scope", "")
            if not isinstance(scope, str) or (scope and indexed.get(scope, {}).get("type") != "cluster"):
                raise ValueError("Target cluster not found.")
            prefix = scope + "/" if scope else ""
            terminals = []
            if all_outputs:
                for node in indexed.values():
                    definition = node["_definition"]
                    if not node["_scope"].startswith(prefix) or node["_disabled"] or node["mode"]:
                        continue
                    inputs = node["inputs"]
                    if node["type"] in {"lut_generator", "image_comparer"} and any(
                        not inputs.get(port) for port, _ in definition.ports if port not in definition.optional_ports
                    ):
                        continue
                    if node["type"] == "save_image" and not inputs.get("image"):
                        continue
                    if node["type"] == "super_saver" and str(node.get("params", {}).get("txt", "")).strip():
                        terminals.append(node)
                        continue
                    if definition.run_target and definition.editor not in {"display", "super-saver"}:
                        terminals.append(node)
                        continue
                    if (definition.terminal or definition.run_target) and isinstance(inputs, dict) and any(
                        inputs.get(port) for port, _ in definition.ports
                    ):
                        terminals.append(node)
            targets = [node.get("id") for node in terminals] or [payload.get("target")]
            run.start_progress(planned_nodes(indexed, targets, None if all_outputs else payload.get('output')))
            log.info("Job %s · %d node(s), %d target(s)", job, len(indexed), len(targets))
            results, timings, saved = {}, {}, []
            report = mcp_results.Report(OUTPUTS) if mcp_enabled() else None
            seed_updates = {}
            clipboard_value = None
            def image_workflow():
                return public_workflow(workflow, {**payload.get("_queued_seeds", {}), **seed_updates})

            TMP.mkdir(parents=True, exist_ok=True)
            replace = set()
            image_names = {}
            with (TemporaryDirectory(prefix="run-", dir=TMP) as directory,
                  exports(Path(directory), destination=OUTPUTS if all_outputs else None, replace=replace,
                          workflow=image_workflow, image_names=image_names)):
                staging = Path(directory)
                target_output = None if all_outputs else payload.get("output")
                writers = {}

                def start_item(index, total):
                    run.start_batch_item(index, total)
                    if total > 1:
                        log.info("Job %s · image %d/%d", job, index + 1, total)

                def receive_item(values, index, lengths):
                    nonlocal clipboard_value
                    previews = {}
                    for target, value in values.items():
                        node = indexed[target]
                        definition = node["_definition"]
                        if isinstance(value, Series) and value.length == 0 and definition.editor == "preview":
                            preview_cache.clear(preview_cache.namespace(workflow), target)
                            value = preview_cache.BatchPreview(None, 0)
                        if definition.editor == "preview" and lengths[target] > 1 and isinstance(value, Image.Image):
                            if target not in writers:
                                writers[target] = preview_cache.BatchWriter(
                                    preview_cache.namespace(workflow), target, lengths[target])
                            value = writers[target].append(value, image_workflow())
                        if node["type"] == "copy_to_clipboard":
                            if isinstance(value, Series):
                                value = value.item(value.length - 1) if value.length else None
                            clipboard_value = value
                        result = result_payload(value, payload.get("preview") is not False, comparison_files=True,
                                                workflow=image_workflow())
                        results[target] = result
                        if definition.editor in {"preview", "image-compare"}:
                            previews[target] = result
                        run.complete_node(target)
                    if all_outputs:
                        # Each completed image is durable before the next image starts.
                        with run.condition:
                            run.checkpoint()
                            published = commit_exports(staging, OUTPUTS, replace, image_names=image_names)
                            saved.extend(published.values())
                            run.publish_files(published.values())
                        for file in published.values():
                            log.info("Job %s saved · %s", job, file)
                        for target in values:
                            kind, body, _ = results[target]
                            if kind.startswith("application/json"):
                                value = json.loads(body).get("value")
                                if isinstance(value, str) and value in published:
                                    results[target] = result_payload(published[value], True)
                    for target, result in previews.items():
                        run.publish_preview(target, result)

                def publish_display(target, value):
                    # Show a display node's value as soon as it is known, before the rest of the run.
                    # A sequence may still be computing item by item: it is shown at the end.
                    if indexed[target]["_definition"].editor != "display" or isinstance(value, Series):
                        return
                    run.publish_preview(target, result_payload(value, payload.get("preview") is not False))

                values, timing = evaluate(workflow, targets, target_output, checkpoint=run.checkpoint,
                                          execution_number=run.number, multiple=True, skip_inactive=bool(terminals),
                                          indexed=indexed, seed_updates=seed_updates if all_outputs else None,
                                          queued_seeds=payload.get("_queued_seeds"), on_step=report_step,
                                          on_progress=run.report_progress, on_item=receive_item, on_batch=start_item,
                                          on_value=publish_display, on_editor_result=report.collect if report else None)
                for step in timing:
                    previous = timings.get(step["id"])
                    if previous is None or previous["cached"]:
                        timings[step["id"]] = step
                has_exports = all_outputs and any(path.is_file() for path in staging.rglob("*"))
                if has_exports or clipboard_value is not None:
                    run.begin_save()
                if clipboard_value is not None:
                    from nodes.copy_to_clipboard import copy
                    copy(clipboard_value)
                if has_exports:
                    published = commit_exports(staging, OUTPUTS, replace, image_names=image_names)
                    saved.extend(published.values())
                    for target, (kind, body, headers) in results.items():
                        if kind.startswith("application/json"):
                            value = json.loads(body).get("value")
                            if isinstance(value, str) and value in published:
                                results[target] = result_payload(published[value], True)
                if not has_exports and clipboard_value is None:
                    run.checkpoint()
            run.mcp_report = report
            run.finish("completed", results=results, timings=list(timings.values()), saved=saved,
                       copied=clipboard_value is not None, seeds=seed_updates)
            log.info("Job %s %s in %.2f s", job, run.state, perf_counter() - started)
    except RunStopped:
        run.finish("stopped")
        log.info("Job %s stopped after %.2f s", job, perf_counter() - started)
    except (ValueError, RuntimeError, OSError, OverflowError, Image.DecompressionBombError) as exc:
        run.finish("failed", error=str(exc))
        log.error("Job %s %s after %.2f s · %s", job, run.state, perf_counter() - started, exc)
    except Exception:
        log.exception("Job %s hit an internal error", job)
        run.finish("failed", error="An internal error interrupted the run.")


def unavailable_schema_types(workflow):
    """Never infer a schema from an imported workflow or display-only placeholder."""
    unknown = set()
    for node in workflow["nodes"]:
        kind = node_type(node)
        if kind not in NODE_DESCRIPTIONS and kind not in CUSTOM_NODES.known_schemas:
            unknown.add(kind)
        if kind == "cluster":
            unknown.update(unavailable_schema_types(node["graph"]))
    return unknown


UNKNOWN_SCHEMA_MESSAGE = ("Cannot save a workflow with an unavailable node whose field schema is unknown. "
                          "Export a sanitized copy, then reopen the original after enabling the pack.")


def public_workflow(workflow, seeds=None, prefix=""):
    nodes = []
    for node in workflow["nodes"]:
        kind = node_type(node)
        definition = NODE_DESCRIPTIONS.get(kind)
        if definition is not None:
            # Loaded editors may have additional native state (asset, engine, etc.).
            fields = definition.get("fields", {})
            params = {key: value for key, value in node.get("params", {}).items()
                      if not fields.get(key, {}).get("password")}
        else:
            fields = CUSTOM_NODES.known_schemas.get(kind, {})
            params = {key: value for key, value in node.get("params", {}).items()
                      if fields.get(key) is False}
        node_id = prefix + node["id"]
        if definition is not None and seeds and node_id in seeds:
            params["seed"] = seeds[node_id]
            if kind in {"seed", "random_number"}:
                params["seed_mode"] = "fixed"
        clean = {**node, "params": params}
        if kind == "cluster":
            clean["graph"] = public_workflow(node["graph"], seeds, node_id + "/")
        nodes.append(clean)
    return {**workflow, "nodes": nodes}


def sanitized_workflow_copy(workflow):
    validate_acyclic(index_workflow(workflow, allow_missing=True))
    return public_workflow(workflow)


def save_public_workflow(folder, name, workflow, expected=None):
    if unavailable_schema_types(workflow):
        raise ValueError(UNKNOWN_SCHEMA_MESSAGE)
    # Check the on-disk original as well as the submitted graph. Removing a missing
    # node in the browser must not bypass protection of an irreplaceable original.
    with WORKFLOW_LOCK:
        directory = folder_path(WORKFLOWS, folder)
        try:
            original = read_workflow(directory, workflow_name(name))["workflow"]
        except FileNotFoundError:
            pass
        else:
            validate_acyclic(index_workflow(original, allow_missing=True))
            if unavailable_schema_types(original):
                raise ValueError(UNKNOWN_SCHEMA_MESSAGE)
        return save_workflow(WORKFLOWS, folder, name, public_workflow(workflow), expected)


class Handler(BaseHTTPRequestHandler):
    def log_request(self, code="-", size="-"):
        path = urlsplit(self.path).path
        if isinstance(code, int) and code >= 400 and not (code == 404 and path.startswith("/api/previews/")):
            log.warning("HTTP %s %s · %d", self.command, path, code)

    def log_error(self, message, *args):
        log.warning("HTTP · " + message, *args)

    def reply(self, status, content_type, body, headers=None, *, cache="no-store"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        try:
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            # The browser can close a pending request during reload or restart.
            self.close_connection = True

    def json(self, status, payload):
        self.reply(status, "application/json; charset=utf-8", json.dumps(payload).encode())

    def serve_audio(self, path):
        with path.open("rb") as audio:
            total = os.fstat(audio.fileno()).st_size
            start, end = 0, total - 1
            range_header = self.headers.get("Range")
            if range_header:
                match = re.fullmatch(r"bytes=([0-9]{0,16})-([0-9]{0,16})", range_header)
                if match and (match[1] or match[2]):
                    if match[1]:
                        start = int(match[1])
                        if match[2]:
                            end = min(end, int(match[2]))
                    else:
                        start = max(0, total - int(match[2]))
                if not match or not (match[1] or match[2]) or not 0 <= start <= end < total:
                    self.reply(416, "audio/wav", b"", {"Content-Range": f"bytes */{total}"})
                    return
            self.send_response(206 if range_header else 200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Cache-Control", "private, max-age=3600")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Accept-Ranges", "bytes")
            if range_header:
                self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
            self.end_headers()
            audio.seek(start)
            try:
                remaining = end - start + 1
                while remaining and (chunk := audio.read(min(remaining, 256 * 1024))):
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

    def check_host(self):
        host = self.headers.get("Host")
        expected = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
        if host not in expected:
            raise ValueError("Use the local address shown when the server starts.")
        origin = self.headers.get("Origin")
        if origin and origin != f"http://{host}":
            raise ValueError("External request rejected.")

    def mcp_route(self, path):
        if not mcp_enabled():
            self.json(403, {"error": MCP_DISABLED})
            return None
        route = "/api/" + path.removeprefix("/api/mcp/")
        run = RUN_ROUTE.fullmatch(unquote(route))
        if self.command == "GET":
            allowed = route in {"/api/nodes", "/api/workflows"} or (
                run and (run[2] is None or run[3] is not None))
        else:
            allowed = route == "/api/runs" or (run and run[2] == "stop") or re.fullmatch(
                r"/api/queue/[a-f0-9]{32}/cancel", route)
        if not allowed:
            self.json(404, {"error": "MCP resource not found."})
            return None
        return route

    def do_GET(self):
        try:
            self.check_host()
        except ValueError as exc:
            self.json(403, {"error": str(exc)})
            return

        address = urlsplit(self.path)
        path = address.path
        if path.startswith("/api/model-manager/"):
            try:
                operation = path.rsplit("/", 1)[-1]
                handlers = {"catalog": MODEL_DOWNLOADS.catalogue, "status": MODEL_DOWNLOADS.status,
                            "installed": MODEL_DOWNLOADS.inventory}
                if operation not in handlers:
                    self.json(404, {"error": "Unknown model manager operation."})
                elif operation == "status":
                    since = address.query.removeprefix("since=") if address.query.startswith("since=") else None
                    self.json(200, MODEL_DOWNLOADS.status(since))
                else:
                    self.json(200, handlers[operation]())
            except (ValueError, OSError, RuntimeError) as exc:
                self.json(400, {"error": str(exc)[:500]})
            return
        if path == "/api/model-paths":
            try:
                self.json(200, model_paths.status(COMPONENT_FOLDERS.values()))
            except (OSError, ValueError, RuntimeError) as exc:
                self.json(400, {"error": str(exc)})
            return
        if path == "/api/mcp":
            self.json(200, mcp_settings())
            return
        if path.startswith("/api/mcp/"):
            path = self.mcp_route(path)
            if path is None:
                return
        if path == "/api/manager":
            self.json(200, CUSTOM_NODES.status())
            return
        if path == "/api/manager/install":
            self.json(200, PACK_INSTALLER.status())
            return
        if path == "/api/manager/versions":
            try:
                url = parse_qs(address.query).get("url", [""])[0]
                self.json(200, RELEASE_CACHE.status(url, refresh=parse_qs(address.query).get("refresh") == ["1"]))
            except Exception as exc:
                self.json(400, {"error": str(exc)[:1000]})
            return
        if path == "/api/manager/registry":
            data = REGISTRY_BROWSER.status(refresh=parse_qs(address.query).get("refresh") == ["1"])
            data["spaghuiVersion"] = UPDATES.running_version
            self.json(200, data)
            return
        if path == "/api/updates":
            self.json(200, UPDATES.status())
            return
        if node_extensions.serve_editor(self) or node_extensions.dispatch(self, NODE_ROUTES, "GET"):
            return
        audio_preview = AUDIO_PREVIEW_ROUTE.fullmatch(path)
        if audio_preview and "secret_load_audio" in CATALOG:
            from nodes.secret_load_audio.playback import playback_file

            try:
                audio = playback_file(audio_preview[1])
            except (ValueError, OSError, RuntimeError) as exc:
                self.json(400, {"error": str(exc)})
                return
            self.serve_audio(audio)
            return
        if path == "/api/status":
            self.json(200, {**backend_status(), "editorProtocol": 3, "projectRoot": str(ROOT)})
            return
        if path == "/api/logs":
            try:
                after = max(0, int(parse_qs(address.query, max_num_fields=1).get("after", ["0"])[0]))
            except ValueError:
                self.json(400, {"error": "Invalid console cursor."})
            else:
                self.json(200, log_history.since(after))
            return
        if "model_only_lora_stack" in CATALOG and path in {"/api/loras", "/api/loras/info", "/api/loras/preview"}:
            from nodes.model_only_lora_stack.files import IMAGE_EXTENSIONS, companion, list_loras, lora_path, read_triggers

            try:
                if path == "/api/loras":
                    self.json(200, {"files": list_loras()})
                else:
                    query = parse_qs(address.query, max_num_fields=1)
                    model = lora_path(query.get("name", [""])[0])
                    preview = companion(model, IMAGE_EXTENSIONS)
                    if path == "/api/loras/info":
                        trigger, source = read_triggers(model)
                        self.json(200, {"preview": preview is not None, "trigger": trigger, "source": source})
                    elif preview is None:
                        self.json(404, {"error": "LoRA preview not found."})
                    else:
                        image = imaging.read_image(preview)
                        image.thumbnail((320, 320), Image.Resampling.LANCZOS)
                        self.reply(200, "image/png", imaging.png(image))
            except FileNotFoundError as exc:
                self.json(404, {"error": str(exc)})
            except (ValueError, OSError, RuntimeError, Image.DecompressionBombError) as exc:
                self.json(400, {"error": str(exc)})
            return
        if path == "/api/workflows":
            try:
                query = parse_qs(address.query, max_num_fields=2, keep_blank_values=True)
                folder = query.get("folder", [""])[0]
                if "name" not in query:
                    self.json(200, browse_workflows(WORKFLOWS, folder))
                else:
                    result = read_workflow(folder_path(WORKFLOWS, folder), query["name"][0])
                    validate_acyclic(index_workflow(result["workflow"], allow_missing=True))
                    self.json(200, {**result, "folder": folder})
            except FileNotFoundError:
                self.json(404, {"error": "Workflow not found."})
            except (OSError, ValueError, RuntimeError) as exc:
                self.json(400, {"error": str(exc)})
            return
        if path == "/api/node-schemas":
            self.json(200, CUSTOM_NODES.known_schemas)
            return
        if path == "/api/nodes":
            self.json(200, NODE_DESCRIPTIONS)
            return
        if path == "/api/resources":
            self.json(200, system_usage())
            return
        if path == "/api/anaglyph/presets":
            from nodes.anaglyph_depth.preset_store import list_presets

            self.json(200, {"presets": list_presets()})
            return
        if path == "/api/runs/current":
            self.json(200, RUNS.current_status())
            return
        if path == "/api/queue":
            self.json(200, RUNS.queue_status())
            return
        cached = preview_cache.ROUTE.fullmatch(path)
        if cached and cached[3] in {"image", "thumbnail", "tile", "mask", "mask-thumbnail"}:
            try:
                variant = cached[3]
                if variant.startswith("mask"):
                    image, mask = preview_cache.load(cached[1], cached[2])
                    if mask is None:
                        mask = alpha_channel(image) or Image.new("L", image.size, 255)
                    _, body, headers = result_payload(mask, variant.endswith("thumbnail"))
                else:
                    query = parse_qs(address.query, max_num_fields=2)
                    index = int(query.get("index", ["0"])[0])
                    revision = query.get("revision", [None])[0]
                    body, headers = preview_cache.original(cached[1], cached[2], index, revision, tile=variant == "tile")
                    if variant != "tile":
                        with Image.open(io.BytesIO(body), formats=("PNG",)) as image:
                            if variant == "thumbnail":
                                _, body, dimensions = result_payload(image, True)
                            else:
                                dimensions = {"X-Image-Size": f"{image.width} x {image.height}"}
                        headers.update(dimensions)
                self.reply(200, "image/png", body, headers)
            except ValueError:
                self.json(400, {"error": "Invalid preview frame."})
            except (OSError, Image.DecompressionBombError):
                self.json(404, {"error": "This preview is unavailable. Run the workflow to refresh it."})
            return
        route = RUN_ROUTE.fullmatch(unquote(path))
        if route and (route[2] is None or route[3] is not None):
            run = RUNS.find(route[1])
            if run is not None and route[2] is None:
                status = run.status()
                report = getattr(run, "mcp_report", None)
                if report and status["state"] == "completed":
                    report.add_to(status, mcp=address.path.startswith("/api/mcp/"))
                self.json(200, status)
            elif run is not None and (result := run.result(route[3])) is not None:
                content_type, body, headers = result
                self.reply(200, content_type, body, headers)
            else:
                self.json(404, {"error": "Run or result not found."})
            return
        if path == "/demo.png":
            self.reply(200, "image/png", imaging.png(DEMO))
            return
        if path.startswith("/api/assets/") and path.endswith("/sample"):
            asset = path[len("/api/assets/"):-len("/sample")]
            try:
                query = parse_qs(address.query, max_num_fields=2)
                x, y = (float(query.get(key, ["nan"])[0]) for key in ("x", "y"))
                if not (0 <= x < 1 and 0 <= y < 1):
                    raise ValueError("Invalid sample coordinates.")
            except ValueError as exc:
                self.json(400, {"error": str(exc)})
                return
            try:
                image = load_asset(asset)
                left, top = int(x * image.width), int(y * image.height)
                pixel = image.crop((left, top, left + 1, top + 1))
                rgb = display_image(pixel).convert("RGB").getpixel((0, 0))
                self.json(200, {"rgb": rgb})
            except (ValueError, OSError, Image.DecompressionBombError):
                self.json(404, {"error": "Local image not found."})
            return
        asset_route = re.fullmatch(r"/api/assets/(demo|[a-f0-9]{64})/(preview|image|mask)", path)
        if asset_route:
            asset, variant = asset_route.groups()
            try:
                source = DEMO if asset == "demo" else load_asset(asset)
                if variant == "mask":
                    image = alpha_channel(source) or Image.new("L", source.size, 255)
                else:
                    image = display_image(source)
                if variant == "preview":
                    image.thumbnail((480, 320), Image.Resampling.LANCZOS)
                self.reply(200, "image/png", imaging.png(image), cache="private, max-age=31536000, immutable")
            except (ValueError, OSError, Image.DecompressionBombError):
                self.json(404, {"error": "Local image not found."})
            return
        route = NODE_WEB_ROUTE.fullmatch(unquote(path))
        if route:
            root = NODE_WEB.get(route[1])
            parts = route[2].split("/")
            if root is not None and all(
                part not in {"", ".", ".."} and "\\" not in part and ":" not in part for part in parts
            ):
                try:
                    asset = root.joinpath(*parts).resolve(strict=True)
                    content_type = NODE_WEB_TYPES.get(asset.suffix.lower())
                    if not asset.is_relative_to(root) or content_type is None:
                        raise FileNotFoundError(asset)
                    body = asset.read_bytes()
                except (OSError, RuntimeError, ValueError):
                    pass
                else:
                    self.reply(200, content_type, body)
                    return
            self.json(404, {"error": "Node web resource not found."})
            return
        routes = {
            "/logonode.svg": ("logonode.svg", "image/svg+xml"),
            "/": ("index.html", "text/html; charset=utf-8"),
            "/mcp-graph.js": ("mcp-graph.js", "text/javascript; charset=utf-8"),
            "/mcp-creaprompt.js": ("mcp-creaprompt.js", "text/javascript; charset=utf-8"),
            "/mcp-modes.js": ("mcp-modes.js", "text/javascript; charset=utf-8"),
            "/mcp-extender.js": ("mcp-extender.js", "text/javascript; charset=utf-8"),
            "/mcp-live.js": ("mcp-live.js", "text/javascript; charset=utf-8"),
            "/app.js": ("app.js", "text/javascript; charset=utf-8"),
            "/model-manager.js": ("model-manager.js", JS_MIME),
            "/model-manager.css": ("model-manager.css", "text/css; charset=utf-8"),
            "/model-paths.js": ("model-paths.js", JS_MIME),
            "/model-paths.css": ("model-paths.css", "text/css; charset=utf-8"),
            "/custom-nodes-manager.js": ("custom-nodes-manager.js", JS_MIME),
            "/custom-nodes-manager.css": ("custom-nodes-manager.css", "text/css; charset=utf-8"),
            "/updates.js": ("updates.js", "text/javascript; charset=utf-8"),
            "/clusters.js": ("clusters.js", "text/javascript; charset=utf-8"),
            "/groups.js": ("groups.js", "text/javascript; charset=utf-8"),
            "/metanodes.js": ("metanodes.js", "text/javascript; charset=utf-8"),
            "/anaglyph-presets.js": ("anaglyph-presets.js", "text/javascript; charset=utf-8"),
            "/style.css": ("style.css", "text/css; charset=utf-8"),
        }
        if path not in routes:
            self.json(404, {"error": "Resource not found."})
            return
        name, content_type = routes[path]
        self.reply(200, content_type, (WEB_ROOT / name).read_bytes())

    def do_POST(self):
        try:
            path = urlsplit(self.path).path
            if path == mcp_editor.PREFIX + "poll":
                # A passive long poll must not keep Update / Restart busy.
                # All editor commands still enter the normal request scope.
                self.handle_post()
                return
            with UPDATES.request_scope(path):
                self.handle_post()
        except ValueError as exc:
            self.json(409, {"error": str(exc)})

    def remove_model(self, payload):
        prepared = MODEL_DOWNLOADS.prepare_removal(payload)
        # Keep renders and model path changes out of the commit. The installer
        # sees the reservation via busy(), so its gate need not span NAS I/O.
        if not RUN_LOCK.acquire(blocking=False):
            raise ValueError("Finish the current workflow before removing a model.")
        try:
            with INSTALL_GATE:
                state = RUNS.queue_status()
                if state["active"] or state["pending"] or PACK_INSTALLER.status()["state"] == "running":
                    raise ValueError("Finish queued workflows or pack installation before removing a model.")
                MODEL_DOWNLOADS.reserve_removal(prepared)
            return MODEL_DOWNLOADS.finish_removal(prepared)
        finally:
            RUN_LOCK.release()

    def handle_post(self):
        try:
            self.check_host()
            path = urlsplit(self.path).path
            length = int(self.headers.get("Content-Length", 0))
            if path.startswith("/api/model-manager/"):
                if self.headers.get_content_type() != "application/json" or not 0 < length <= 2 * 1024 * 1024:
                    raise ValueError("Invalid model manager request.")
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise ValueError("Invalid model manager payload.")
                handlers = {"enqueue": MODEL_DOWNLOADS.enqueue, "action": MODEL_DOWNLOADS.action,
                            "token": MODEL_DOWNLOADS.configure_token, "workflow": MODEL_DOWNLOADS.workflow,
                            "size": MODEL_DOWNLOADS.lookup, "remove": self.remove_model}
                operation = path.rsplit("/", 1)[-1]
                if operation not in handlers:
                    self.json(404, {"error": "Unknown model manager operation."})
                else:
                    try:
                        self.json(200, handlers[operation](payload))
                    except (TypeError, KeyError) as exc:
                        raise ValueError("Invalid model manager payload.") from exc
                return
            if path == "/api/mcp":
                if self.headers.get_content_type() != "application/json" or not 0 < length <= 1024:
                    raise ValueError("Invalid MCP settings request.")
                self.json(200, set_mcp_enabled(json.loads(self.rfile.read(length))))
                return
            if path.startswith(mcp_editor.PREFIX):
                EDITOR.post(self, path, length)
                return
            mcp_request = path.startswith("/api/mcp/")
            if mcp_request:
                path = self.mcp_route(path)
                if path is None:
                    return
            if path == "/api/manager/install":
                if self.headers.get_content_type() != "application/json" or not 0 < length <= 16384:
                    raise ValueError("Invalid install request.")
                payload = json.loads(self.rfile.read(length))
                with INSTALL_GATE:
                    if update_jobs_busy():
                        raise ValueError("Finish current workflows or installation before installing a pack.")
                    job = PACK_INSTALLER.start(payload, UPDATES.running_version, CATALOG)
                self.json(202, job)
                return
            if path == "/api/manager/configure":
                if self.headers.get_content_type() != "application/json" or not 0 < length <= 16384:
                    raise ValueError("Invalid manager request.")
                self.json(200, CUSTOM_NODES.configure(json.loads(self.rfile.read(length))))
                return
            if path == "/api/updates/zip":
                if self.headers.get_content_type() != "application/json" or not 0 < length <= 128:
                    raise ValueError("Invalid ZIP selection request.")
                if json.loads(self.rfile.read(length)) != {}:
                    raise ValueError("Choose a local ZIP using the file picker.")
                selected, _ = run_picker(Path.home() / "Downloads", "Select a trusted SpaghUI release ZIP", "release")
                self.json(200, UPDATES.select_zip(selected))
                return
            if path in {"/api/updates/check", "/api/updates/apply", "/api/updates/restart", "/api/updates/stop"}:
                if self.headers.get_content_type() != "application/json" or not 0 < length <= 16384:
                    raise ValueError("Invalid update request.")
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise ValueError("Invalid update request.")
                if path.endswith("/stop"):
                    UPDATES.prepare_restart("stop")
                    self.json(202, {"stopping": True, "pid": os.getpid()})
                    def stop_after_reply():
                        time.sleep(.3)
                        self.server.shutdown()
                    threading.Thread(target=stop_after_reply, daemon=True).start()
                elif path.endswith("/restart"):
                    UPDATES.prepare_restart()
                    try:
                        restart_application(self.server, ROOT, normal_mode=payload.get("normalMode") is True)
                    except Exception:
                        with UPDATES.lock:
                            UPDATES.busy = False
                            UPDATES.maintenance = UPDATES.needs_restart
                        raise
                    self.json(202, UPDATES.status())
                else:
                    self.json(202, UPDATES.start("check" if path.endswith("/check") else "apply",
                                                payload.get("target"), payload.get("expected")))
                return
            if node_extensions.dispatch(self, NODE_ROUTES, "POST"):
                return
            cached = preview_cache.ROUTE.fullmatch(path)
            if cached and cached[3] == "clear":
                preview_cache.clear(cached[1], cached[2])
                self.json(200, {"cleared": True})
                return
            if cached and cached[3] == "paste":
                if self.headers.get_content_type() != "application/octet-stream" or not 0 < length <= MAX_IMAGE_UPLOAD:
                    raise ValueError("Image uploads are limited to 160 MiB.")
                preview_cache.save(cached[1], cached[2], imaging.decode(self.rfile.read(length)))
                self.json(200, {"stored": True})
                return
            edit = re.fullmatch(r"/api/queue/(?:(clear|clear-history|stop-all)|([a-f0-9]{32})/(front|cancel))", path)
            if edit:
                with MCP_GATE:
                    if mcp_request and not mcp_enabled():
                        self.json(403, {"error": MCP_DISABLED})
                        return
                    RUNS.edit_pending(edit[1] or edit[3], edit[2])
                self.json(200, RUNS.queue_status())
                return
            if path == "/api/assets":
                if self.headers.get_content_type() != "application/octet-stream":
                    raise ValueError("Invalid image upload format.")
                if not 0 < length <= MAX_IMAGE_UPLOAD:
                    raise ValueError("Image uploads are limited to 160 MiB.")
                self.json(201, store_asset(self.rfile.read(length)))
                return
            pickers = {"/api/assets/pick": "image", "/api/audio/pick": "audio", "/api/video/pick": "video"}
            if path in pickers:
                result = pick_media(pickers[path], self.headers.get("X-Video-Extensions"))
                self.json(201 if result else 200, result)
                return
            clipboard = re.fullmatch(r"/api/assets/(demo|[a-f0-9]{64})/clipboard", path)
            if clipboard:
                from nodes.copy_to_clipboard import copy

                asset = clipboard[1]
                copy(DEMO if asset == "demo" else load_asset(asset))
                self.json(200, {"copied": True})
                return
            if path == "/api/files":
                if self.headers.get_content_type() != "application/octet-stream" or not 0 < length <= MAX_UPLOAD:
                    raise ValueError("File size is limited to 32 MB.")
                name = unquote(self.headers.get("X-File-Name", ""))[:240]
                self.json(201, {"key": save_upload(self.rfile.read(length), name)})
                return
            if path == "/api/audio":
                if self.headers.get_content_type() != "application/octet-stream" or not 0 < length <= MAX_AUDIO_UPLOAD:
                    raise ValueError("Audio uploads are limited to 256 MB.")
                name = unquote(self.headers.get("X-File-Name", ""))[:240]
                if Path(name).suffix.lower() not in AUDIO_EXTENSIONS:
                    raise ValueError("Choose a WAV, FLAC, MP3, Ogg, AAC, AIFF, or ALAC audio file.")
                self.json(201, {"key": save_upload_stream(self.rfile, length, name)})
                return
            if path == "/api/workflows/image":
                if self.headers.get_content_type() != "application/octet-stream" or not 0 < length <= MAX_IMAGE_UPLOAD:
                    raise ValueError("Image uploads are limited to 160 MiB.")
                with Image.open(io.BytesIO(self.rfile.read(length)), formats=("PNG", "JPEG", "WEBP", "TIFF")) as image:
                    workflow = imaging.read_workflow(image)
                validate_acyclic(index_workflow(workflow, allow_missing=True))
                self.json(200, {"workflow": workflow})
                return
            if path in {"/api/models/directory", "/api/models/pick"}:
                if self.headers.get_content_type() != "application/json" or not 0 < length <= 32 * 1024:
                    raise ValueError("Invalid directory picker request.")
                payload = json.load(io.BytesIO(self.rfile.read(length)))
                if not isinstance(payload, dict):
                    raise ValueError("Invalid directory picker request.")
                kind = payload.get("kind", "tensorrt")
                if not isinstance(kind, str) or kind not in MODEL_FORMATS:
                    raise ValueError("Invalid model type.")
                if path == "/api/models/pick":
                    self.json(200, {"path": pick_directory(model_directory(kind), "Choose Model Directory")})
                elif "path" in payload:
                    self.json(200, save_models_directory(kind, payload["path"]))
                else:
                    raise ValueError("Directory path is missing.")
                return
            if path in {"/api/model-paths", "/api/model-paths/pick"}:
                if self.headers.get_content_type() != "application/json" or not 0 < length <= 128 * 1024:
                    raise ValueError("Invalid model paths request.")
                payload = json.load(io.BytesIO(self.rfile.read(length)))
                if path.endswith("/pick"):
                    if not isinstance(payload, dict) or not isinstance(payload.get("key"), str):
                        raise ValueError("Invalid model folder selection.")
                    key = payload["key"]
                    if key != "root" and key not in model_paths.categories(COMPONENT_FOLDERS.values()):
                        raise ValueError("Unknown model folder.")
                    current = payload.get("path", "")
                    if not isinstance(current, str) or len(current) > 4096:
                        raise ValueError("Invalid directory path.")
                    initial = Path(current).expanduser() if current else None
                    if initial is None or not initial.is_absolute() or not initial.is_dir():
                        initial = MODELS if key == "root" else model_paths.preferred_directory(key)
                    self.json(200, {"path": pick_directory(initial, "Choose Model Directory")})
                else:
                    if not RUN_LOCK.acquire(blocking=False):
                        raise ValueError("Finish current workflows before changing model paths.")
                    try:
                        if update_jobs_busy():
                            raise ValueError("Finish current workflows or installation before changing model paths.")
                        with MODEL_DOWNLOADS.lock:
                            if MODEL_DOWNLOADS.has_pending():
                                raise ValueError("Finish or cancel pending model downloads before changing model paths.")
                            self.json(200, model_paths.save_settings(payload, COMPONENT_FOLDERS.values()))
                    finally:
                        RUN_LOCK.release()
                return
            if path in {"/api/depth-weights", "/api/depth-weights/pick"}:
                if self.headers.get_content_type() != "application/json" or not 0 < length <= 1024:
                    raise ValueError("Invalid depth weights request.")
                payload = json.load(io.BytesIO(self.rfile.read(length)))
                kind = payload.get("kind") if isinstance(payload, dict) else None
                self.json(200, depth_weights(kind, path.endswith("/pick")))
                return
            if path in {"/api/checkpoints", "/api/checkpoints/pick"}:
                if self.headers.get_content_type() != "application/json" or not 0 < length <= 32 * 1024:
                    raise ValueError("Invalid checkpoint request.")
                payload = json.load(io.BytesIO(self.rfile.read(length)))
                if not isinstance(payload, dict) or not isinstance(payload.get("kind"), str):
                    raise ValueError("Invalid checkpoint type.")
                folder = COMPONENT_FOLDERS.get(payload["kind"])
                raw = payload.get("path")
                if folder is None or not isinstance(raw, str):
                    raise ValueError("Invalid checkpoint selection.")
                try:
                    candidate = Path(raw).expanduser()
                    absolute = candidate.is_absolute()
                    selected_file = model_paths.resolve_model(folder, raw) if raw.strip() else None
                except (OSError, ValueError, RuntimeError):
                    # An invalid imported path must not disable the picker.
                    # Never resolve a parent traversal or change a saved selection.
                    selected_file = None
                    absolute = False
                initial = selected_file.parent if selected_file and selected_file.is_file() else model_paths.preferred_directory(folder)
                if path.endswith("/pick"):
                    label = "VAE" if payload["kind"] == "vae" else "Model"
                    chosen = pick_directory(initial, f"Choose {label}", "checkpoint")
                    self.json(200, {"path": model_paths.relative_choice(folder, chosen) if chosen else None})
                elif absolute:
                    directory = candidate.parent
                    files = sorted((entry.name for entry in directory.iterdir() if entry.is_file()
                                    and entry.suffix.lower() == ".safetensors"), key=str.casefold) if directory.is_dir() else []
                    self.json(200, {"directory": str(directory), "files": files,
                                    "projectDefault": False, "selected": candidate.name})
                else:
                    files = model_paths.list_models(folder)
                    self.json(200, {"directory": str(initial), "files": files,
                                    "projectDefault": True, "selected": raw.replace("\\", "/")})
                return
            if "model_only_lora_stack" in CATALOG and path == "/api/loras/pick":
                from nodes.model_only_lora_stack.files import lora_path

                if self.headers.get_content_type() != "application/json" or not 0 < length <= 32 * 1024:
                    raise ValueError("Invalid LoRA picker request.")
                payload = json.load(io.BytesIO(self.rfile.read(length)))
                if not isinstance(payload, dict) or not isinstance(payload.get("path"), str):
                    raise ValueError("Invalid LoRA path.")
                initial = model_paths.resolve_model("loras", payload["path"]) if payload["path"] else None
                directory = initial.parent if initial and initial.is_file() else model_paths.preferred_directory("loras")
                chosen = pick_directory(directory, "Choose a LoRA", "checkpoint")
                if chosen:
                    chosen = model_paths.relative_choice("loras", lora_path(chosen))
                self.json(200, {"path": chosen})
                return
            route = RUN_ROUTE.fullmatch(path)
            if route and route[2] in {"pause", "resume", "stop"}:
                run = RUNS.find(route[1])
                if run is None:
                    self.json(404, {"error": "Run not found."})
                else:
                    with MCP_GATE:
                        if mcp_request and not mcp_enabled():
                            self.json(403, {"error": MCP_DISABLED})
                            return
                        status = run.command(route[2])
                    self.json(200, status)
                return
            if path not in {"/api/render", "/api/runs", "/api/workflows", "/api/workflows/manage",
                            "/api/workflows/export", "/api/workflows/export-image", "/api/directory/pick",
                            "/api/image-batch/count", "/api/anaglyph/presets", "/api/node-parameters/resolve",
                            "/api/node-editor-inputs/resolve"}:
                self.json(404, {"error": "Resource not found."})
                return
            limit = 512 * 1024 + (4 * ((MAX_UPLOAD + 2) // 3) if path.endswith("/export-image") else 0)
            if self.headers.get_content_type() != "application/json" or not 0 < length <= limit:
                raise ValueError("Invalid render request.")
            request = json.load(io.BytesIO(self.rfile.read(length)))
            if not isinstance(request, dict):
                raise ValueError("Invalid render request.")
            if path == "/api/node-editor-inputs/resolve":
                self.json(200, resolve_editor_inputs(request.get("workflow"), request.get("target")))
                return
            if path == "/api/node-parameters/resolve":
                self.json(200, resolve_node_parameters(request.get("workflow"), request.get("target"),
                                                       request.get("fields")))
                return
            if path == "/api/anaglyph/presets":
                from nodes.anaglyph_depth.preset_store import update

                try:
                    self.json(200, update(request))
                except NameConflict:
                    self.json(409, {"error": "This name already exists or the preset has changed. Refresh the list."})
                return
            if path == "/api/workflows/manage":
                try:
                    self.json(200, manage_workflows(WORKFLOWS, request, sanitize=sanitized_workflow_copy))
                except (NameConflict, FileExistsError):
                    self.json(409, {"error": "An item already has that name."})
                return
            if path in {"/api/workflows/export", "/api/workflows/export-image"}:
                graph = request.get("workflow")
                validate_acyclic(index_workflow(graph, allow_missing=True))
                graph = public_workflow(graph)
                if path.endswith("/export-image"):
                    raw = request.get("image")
                    if not isinstance(raw, str):
                        raise ValueError("The workflow screenshot is missing.")
                    self.reply(200, "image/png", imaging.png(imaging.decode(decode_base64(raw)), graph))
                else:
                    blob = (json.dumps(graph, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
                    if len(blob) > imaging.WORKFLOW_LIMIT:
                        blob = json.dumps(graph, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
                    self.reply(200, "application/json; charset=utf-8", blob)
                return
            if path == "/api/workflows":
                workflow = request.get("workflow")
                validate_acyclic(index_workflow(workflow, allow_missing=True))
                try:
                    self.json(200, save_public_workflow(request.get("folder", ""), request.get("name"),
                                                        workflow, request.get("expected")))
                except NameConflict as conflict:
                    self.json(409, {"name": conflict.name, "version": conflict.version,
                                    "error": "A workflow with that name already exists."})
                return
            if path == "/api/directory/pick":
                initial = request.get("path")
                default = MODELS if request.get("kind") == "qwen_model_loader" else ROOT
                directory = Path(initial).expanduser() if isinstance(initial, str) and initial else default
                batch = request.get("kind") == "image_batch"
                if batch and not initial:
                    directory = media_start("image", default)
                if batch:
                    selected, order = run_picker(directory, "Choose Directory", "directory")
                    if selected:
                        remember_media_directory("image", Path(selected), order)
                else:
                    selected = pick_directory(directory, "Choose Directory")
                self.json(200, {"path": selected})
                return
            if path == "/api/image-batch/count":
                workflow = request.get("workflow")
                indexed = index_workflow(workflow)
                target = request.get("target")
                node = indexed.get(target) if isinstance(target, str) else None
                if node is None or node["type"] != "image_batch":
                    raise ValueError("Choose an Image Batch node to count its files.")
                from nodes.image_batch import batch_folder, folder_images

                params = node.get("params", {})
                fields = node["_definition"].fields
                path = _argument(fields["path"], params.get("path", ""))
                recursive = _argument(fields["include_subfolders"], params.get("include_subfolders", False))
                source, port = connection(node["inputs"].get("directory"))
                if source is None:
                    count = len(folder_images(batch_folder(None, path), recursive))
                else:
                    with RUN_LOCK, temporary_exports():
                        try:
                            directory, _ = evaluate(workflow, source, port, indexed=indexed)
                        except InactiveOutput:
                            directory = None
                        count = len(folder_images(batch_folder(directory, path), recursive))
                self.json(200, {"count": count})
                return
            if path == "/api/runs":
                from nodes.seed import queued_seed

                indexed = index_workflow(request.get("workflow"))
                validate_acyclic(indexed)
                count = request.get("count", 1)
                if type(count) is not int or not 1 <= count <= 64:
                    raise ValueError("Enter a batch size from 1 to 64.")
                label = request.get("label")
                label = label.strip()[:120] if isinstance(label, str) else ""
                jobs = []
                queued_graph = request["workflow"]
                has_queue_controls = any(node["_definition"].prepare_queue for node in indexed.values())
                for _ in range(count):
                    graph = deepcopy(queued_graph) if has_queue_controls else queued_graph
                    parameters = prepare_node_parameters(graph)
                    queued_graph = graph
                    seeds = {node_id: queued_seed(node.get("params", {}))
                             for node_id, node in indexed.items() if node["type"] == "seed"}
                    jobs.append({**request, "workflow": graph, "_queued_seeds": seeds,
                                 "_queued_parameters": parameters})
                with INSTALL_GATE, MCP_GATE:
                    if mcp_request and not mcp_enabled():
                        self.json(403, {"error": MCP_DISABLED})
                        return
                    if PACK_INSTALLER.status()["state"] == "running":
                        raise ValueError("Wait for the custom node installation to finish before running a workflow.")
                    runs = RUNS.start_many([lambda task, job=job: execute_run(task, job) for job in jobs],
                                           count=request.get("all") is True, label=label or "Workflow")
                submitted = [{**run.status(), "queuedSeeds": job["_queued_seeds"],
                              "queuedParams": job["_queued_parameters"]}
                             for run, job in zip(runs, jobs, strict=True)]
                self.json(201, {"jobs": submitted} if count > 1 else submitted[0])
                return
            with RUN_LOCK, temporary_exports():
                image, timings = evaluate(request.get("workflow"), request.get("target"), request.get("output"))
                content_type, body, headers = result_payload(image, request.get("preview") is True,
                                                              workflow=public_workflow(request["workflow"]))
            if content_type.startswith("application/json"):
                self.json(200, {**json.loads(body), "timings": timings})
            else:
                self.reply(200, content_type, body, {**headers, "X-Node-Timings": json.dumps(timings, separators=(",", ":"))})
        except (ValueError, RuntimeError, OSError, OverflowError, Image.DecompressionBombError) as exc:
            self.json(400, {"error": str(exc)})


class SpaghUIServer(ThreadingHTTPServer):
    # SO_REUSEADDR permits duplicate listeners on Windows, which can serve old
    # and new catalogs on the same URL. Keep a single owner for this endpoint.
    allow_reuse_address = os.name != "nt"

    def server_bind(self):
        if os.name == "nt":
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def same_project_server(port):
    from spaghui_app.launcher import same_project_server as running
    return running(port)


def main(argv=None):
    global model_directories

    from spaghui_app.launcher import bind_server, port_number, remember_server_port

    cli = argparse.ArgumentParser(description="SpaghUI")
    cli.add_argument("--port", type=port_number,
                     help="Fixed port; default automatically selects a free port starting at 8189")
    cli.add_argument("--no-browser", action="store_true")
    cli.add_argument("--stop-server", action="store_true", help="Stop this project server when idle, without loading nodes")
    cli.add_argument("--console", action="store_true", help="Follow logs when connecting to an existing server")
    cli.add_argument("--safe-mode", action="store_true", help="Skip all community custom nodes for this start only")
    options = cli.parse_args(argv)
    enable_terminal()
    try:
        MODELS.mkdir(exist_ok=True)
    except OSError as exc:
        log.warning("Model directory unavailable · %s", exc)
    TMP.mkdir(exist_ok=True)
    preview_cache.ROOT.mkdir(parents=True, exist_ok=True)
    cuda_cache = ROOT / "cache" / "cuda"
    cuda_cache.mkdir(exist_ok=True)
    os.environ.setdefault("CUDA_CACHE_PATH", str(cuda_cache))
    tempfile.tempdir = str(TMP)
    model_directories = read_model_directories()
    try:
        server, running = bind_server(lambda address: SpaghUIServer(address, Handler), options.port)
    except ValueError as exc:
        cli.error(str(exc))
    if running is not None:
        if options.safe_mode:
            cli.error("Stop the running SpaghUI server before launching with --safe-mode.")
        remember_server_port(running)
        address = f"http://127.0.0.1:{running}"
        log.info("SpaghUI is already running · %s · Reusing the existing server", address)
        if not options.no_browser:
            webbrowser.open(address)
        if options.console:
            from spaghui_app.launcher import follow_server_logs
            follow_server_logs(running)
        return
    with server:
        remember_server_port(server.server_port)
        address = f"http://127.0.0.1:{server.server_port}"
        log.info("SpaghUI · %s", address)
        log.info("Project · %s", ROOT)
        log.info("%s · Python %s · %s", platform.system(), platform.python_version(), sys.executable)
        for line in hardware_summary():
            log.info("%s", line)
        log.info("Loaded %d node types · Curves backend %s", len(CATALOG), "Rust" if curve_native is not None else "Pillow")
        log.info("Workflows · %s · Preview cache · %s", WORKFLOWS, preview_cache.ROOT)
        if not options.no_browser:
            webbrowser.open(address)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            log.info("Server stopped")
    return getattr(server, "console_restart_code", 0)
