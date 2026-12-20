"""Local node-pack support: routes, editor snapshots and CPU image adapters.

Packages own their implementations, assets and routes. This module has no imports
from optional packages and does not require ComfyUI or an additional web server.
"""
import asyncio
from contextvars import ContextVar
from dataclasses import dataclass, field
import inspect
import io
import json
import mimetypes
from pathlib import Path
import re
from urllib.parse import parse_qs, unquote, urlsplit

from PIL import Image
from app_paths import PROJECT_ROOT
from imaging import MAX_IMAGE_PIXELS as MAX_PIXELS

MAX_BODY = 160 * 1024 * 1024
_CONTEXT = ContextVar("node_editor_context", default=None)
EDITOR_ROUTE = re.compile(r"/api/node-editors/([a-f0-9]{32,64})/((?:[a-zA-Z0-9_-]{1,48}/){0,8}[a-zA-Z0-9_-]{1,48})/(state|[a-zA-Z0-9_-]+\.png)")


@dataclass
class Response:
    body: bytes = b""
    status: int = 200
    content_type: str = "application/octet-stream"
    headers: dict = field(default_factory=dict)


class web:
    @staticmethod
    def json_response(data, status=200):
        return Response(json.dumps(data, ensure_ascii=False).encode(), status, "application/json; charset=utf-8")

    @staticmethod
    def Response(*, body=None, text=None, status=200, content_type=None, headers=None, **kwargs):
        return Response(body if body is not None else (text or "").encode(), status,
                        content_type or ("text/plain; charset=utf-8" if text is not None else "application/octet-stream"),
                        dict(headers or {}))

    @staticmethod
    def FileResponse(path, **kwargs):
        path = Path(path)
        return Response(path.read_bytes(), 200, mimetypes.guess_type(path)[0] or "application/octet-stream")


class Routes:
    def __init__(self):
        self.entries = []

    def route(self, method, path):
        def register(callback):
            names = re.findall(r"\{(\w+)\}", path)
            parts = re.split(r"\{\w+\}", path)
            pattern = "([^/]+)".join(re.escape(part) for part in parts)
            self.entries.append((method, re.compile(pattern), names, callback))
            return callback
        return register

    def get(self, path):
        return self.route("GET", path)

    def post(self, path):
        return self.route("POST", path)

    def match(self, method, path):
        for verb, pattern, names, callback in self.entries:
            if verb == method and (match := pattern.fullmatch(path)):
                return callback, dict(zip(names, match.groups()))
        return None


class Request:
    def __init__(self, address, body, match_info, headers=None):
        self.query = {key: values[0] for key, values in parse_qs(urlsplit(address).query).items()}
        from types import SimpleNamespace
        self.rel_url = SimpleNamespace(query=self.query)
        self.match_info = match_info
        self._body = body
        self.headers = headers if headers is not None else {}

    async def json(self):
        return json.loads(self._body.decode("utf-8"))

    async def read(self):
        return self._body


def dispatch(handler, routes, method):
    path = unquote(urlsplit(handler.path).path)
    found = next((result for route in routes if (result := route.match(method, path))), None)
    if not found:
        return False
    try:
        body = b""
        if method == "POST":
            length = int(handler.headers.get("Content-Length", 0))
            if not 0 < length <= MAX_BODY:
                raise ValueError("Request body must contain 1 byte to 160 MiB.")
            body = handler.rfile.read(length)
            if len(body) != length:
                raise ValueError("Incomplete request body.")
        callback, info = found
        result = callback(Request(handler.path, body, info, headers=handler.headers))
        if inspect.isawaitable(result):
            result = asyncio.run(result)
        if not isinstance(result, Response):
            raise TypeError("Node route must return a Response.")
        if result.headers:
            handler.reply(result.status, result.content_type, result.body, result.headers)
        else:
            handler.reply(result.status, result.content_type, result.body)
    except (ValueError, OSError, RuntimeError, TypeError) as exc:
        handler.json(400, {"error": str(exc)})
    return True


class EditorContext:
    def __init__(self, namespace, node_id):
        if not re.fullmatch(r"[a-f0-9]{32,64}", namespace):
            raise ValueError("Invalid editor namespace.")
        if not re.fullmatch(r"(?:[a-zA-Z0-9_-]{1,48}/){0,8}[a-zA-Z0-9_-]{1,48}", node_id):
            raise ValueError("Invalid editor node identifier.")
        self.root = PROJECT_ROOT / "cache" / "node-editors" / namespace / node_id
        self.url = f"/api/node-editors/{namespace}/{node_id}"
        self.inputs = {}
        self.images = {}
        self.params = {}

    def image(self, image, key):
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", key):
            raise ValueError("Invalid editor image key.")
        self.root.mkdir(parents=True, exist_ok=True)
        target = self.root / (key + ".png")
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        from hashlib import sha256
        raw = buffer.getvalue()
        version = sha256(raw).hexdigest()[:16]
        temporary = target.with_suffix(".writing")
        temporary.write_bytes(raw)
        temporary.replace(target)
        info = {"url": f"{self.url}/{key}.png?v={version}",
                "width": image.width, "height": image.height, "revision": version}
        self.images[key] = info
        return info

    def save(self, ui=None):
        self.root.mkdir(parents=True, exist_ok=True)
        target = self.root / "state.json"
        temporary = target.with_suffix(".writing")
        temporary.write_text(json.dumps({"inputs": self.inputs, "images": self.images, "params": self.params, "ui": ui or {}},
                                        ensure_ascii=False), encoding="utf-8")
        temporary.replace(target)
        self.ui = ui  # Only this invocation, never read an older editor cache for job reports.


def editor_image(image, key):
    context = _CONTEXT.get()
    return context.image(image, key) if context else {}


def serve_editor(handler):
    match = EDITOR_ROUTE.fullmatch(unquote(urlsplit(handler.path).path))
    if not match:
        return False
    namespace, node_id, resource = match.groups()
    context = EditorContext(namespace, node_id)
    path = context.root / ("state.json" if resource == "state" else resource)
    if path.is_file():
        handler.reply(200, "application/json" if resource == "state" else "image/png", path.read_bytes())
    else:
        handler.json(404, {"error": "Run this node once to cache its editor inputs."})
    return True


def adapt_node(cls, name, category, *, labels=None, dynamic_layers=0, volatile=False, prepare_queue=None, field_ports=None):
    """Adapt these standalone CPU image/text operations to native graph values."""
    from nodes import Node
    from local_nodes import _argument
    schema = cls.INPUT_TYPES()
    specs = {**schema.get("required", {}), **schema.get("optional", {})}
    if dynamic_layers:
        for index in range(1, dynamic_layers + 1):
            specs[f"L{index}_image"] = ("IMAGE",)
            specs[f"L{index}_mask"] = ("MASK",)
    fields, ports, port_types, optional = {}, [], {}, set()
    type_map = {"IMAGE": "image", "MASK": "image", "STRING": "text", "INT": "number",
                "FLOAT": "number", "BOOLEAN": "boolean"}
    labels = labels or {}
    for key, value in specs.items():
        kind = value[0]
        options = value[1] if len(value) > 1 else {}
        label = labels.get(key, key.replace("_", " ").capitalize())
        if isinstance(kind, (list, tuple)):
            fields[key] = {"kind": "select", "label": label, "default": options.get("default", kind[0]),
                           "options": [(item, str(item)) for item in kind], "optional": False}
        elif kind in {"IMAGE", "MASK"}:
            ports.append((key, label))
            port_types[key] = "image"
            if key in schema.get("optional", {}) or key.startswith("L"):
                optional.add(key)
        else:
            spec = {"kind": type_map[kind], "label": label, "default": options.get("default", ""),
                    "optional": False, "multiline": bool(options.get("multiline"))}
            if kind in {"INT", "FLOAT"}:
                spec.update(minimum=options.get("min"), maximum=options.get("max"),
                            step=1 if kind == "INT" else options.get("step", 0.01))
            fields[key] = spec
            # Keep internal JSON/config fields editable only through the package UI.
            if (field_ports is None or key in field_ports) and not key.endswith(("_json", "_config", "_image")) and key != "textmaker_file":
                ports.append((key, label))
                port_types[key] = spec["kind"]
                optional.add(key)

    names = getattr(cls, "RETURN_NAMES", None) or tuple(f"Output {i+1}" for i in range(len(cls.RETURN_TYPES)))
    output_keys = tuple("out" if len(names) == 1 else f"out_{i}" for i in range(len(names)))

    def process(params, *values, node_context=None, checkpoint=None):
        import numpy as np
        import torch
        args = dict(zip((key for key, _ in ports), values, strict=True))
        args = {key: value for key, value in args.items() if value is not None}
        for key, spec in fields.items():
            args[key] = _argument(spec, args.get(key, params.get(key, spec["default"])))
        if "unique_id" in schema.get("hidden", {}):
            args["unique_id"] = node_context.url if node_context else ""
        for width, height in (("canvas_width", "canvas_height"), ("width", "height")):
            if width in args and height in args and args[width] * args[height] > MAX_PIXELS:
                raise ValueError("Output exceeds 40.96 megapixels.")
        if checkpoint:
            checkpoint()
        if node_context:
            node_context.params = {key: params.get(key, spec["default"]) for key, spec in fields.items()}
        token = _CONTEXT.set(node_context)
        try:
            for key, value in list(args.items()):
                if isinstance(value, Image.Image):
                    if node_context:
                        node_context.inputs[key] = node_context.image(value, f"input_{key}")
                    converted = value.convert("L") if specs[key][0] == "MASK" else value
                    array = np.asarray(converted).astype(np.float32) / 255.0
                    if array.ndim == 2 and specs[key][0] == "IMAGE":
                        array = np.repeat(array[..., None], 3, axis=-1)
                    args[key] = torch.from_numpy(array.copy()).unsqueeze(0)
            with torch.inference_mode():
                result = getattr(cls(), cls.FUNCTION)(**args)
            ui = result.get("ui", {}) if isinstance(result, dict) else {}
            result = result["result"] if isinstance(result, dict) else result
            if node_context:
                ui = {**ui, "result_text": [value for value in result if isinstance(value, str)]}
                node_context.save(ui)
            outputs = {}
            for key, kind, value in zip(output_keys, cls.RETURN_TYPES, result, strict=True):
                if kind in {"IMAGE", "MASK"}:
                    if torch.is_tensor(value):
                        array = value.detach().to(device="cpu", dtype=torch.float32).numpy()
                    else:
                        array = np.asarray(value)
                    if array.ndim >= 3 and array.shape[0] == 1:
                        array = array[0]
                    if array.ndim == 3 and array.shape[-1] == 1:
                        array = array[..., 0]
                    value = Image.fromarray(np.rint(np.clip(array, 0, 1) * 255).astype(np.uint8))
                elif kind == "INT":
                    value = int(value)
                elif kind == "STRING":
                    value = str(value)
                outputs[key] = value
            return outputs
        finally:
            _CONTEXT.reset(token)

    return Node(name, "▧", category, process, ports=tuple(ports), fields=fields,
                outputs=tuple(zip(output_keys, (labels.get(item, item.replace("_", " ").capitalize()) for item in names))),
                port_types=port_types, output_types=dict(zip(output_keys, (type_map[kind] for kind in cls.RETURN_TYPES))),
                optional_ports=frozenset(optional), preserve_mode=True, uses_checkpoint=True,
                uses_node_context=True, dynamic_port_pattern=r"L(\d+)_(image|mask)" if dynamic_layers else None,
                volatile=volatile, prepare_queue=prepare_queue)
