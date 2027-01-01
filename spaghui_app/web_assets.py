"""Serve the editor allowlist and registered node assets without importing the server."""
import re
from urllib.parse import unquote

from app_paths import APP_ROOT

WEB_ROOT = APP_ROOT / "web"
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

EDITOR_ROUTES = {
    "/logonode.svg": ("logonode.svg", "image/svg+xml"),
    "/": ("index.html", "text/html; charset=utf-8"),
    "/mcp-graph.js": ("mcp-graph.js", JS_MIME),
    "/mcp-creaprompt.js": ("mcp-creaprompt.js", JS_MIME),
    "/mcp-modes.js": ("mcp-modes.js", JS_MIME),
    "/mcp-extender.js": ("mcp-extender.js", JS_MIME),
    "/mcp-live.js": ("mcp-live.js", JS_MIME),
    "/color-picker.js": ("color-picker.js", JS_MIME),
    "/node-notes.js": ("node-notes.js", JS_MIME),
    "/mcp-menu.js": ("mcp-menu.js", JS_MIME),
    "/irc-chat.js": ("irc-chat.js", JS_MIME),
    "/irc-chat.css": ("irc-chat.css", NODE_WEB_TYPES[".css"]),
    "/node-library.js": ("node-library.js", JS_MIME),
    "/media-preview.js": ("media-preview.js", JS_MIME),
    "/model-controls.js": ("model-controls.js", JS_MIME),
    "/lora-stack.js": ("lora-stack.js", JS_MIME),
    "/image-import.js": ("image-import.js", JS_MIME),
    "/workflow-library.js": ("workflow-library.js", JS_MIME),
    "/workflow-io.js": ("workflow-io.js", JS_MIME),
    "/workflow-session.js": ("workflow-session.js", JS_MIME),
    "/run-queue.js": ("run-queue.js", JS_MIME),
    "/run-results.js": ("run-results.js", JS_MIME),
    "/run-submission.js": ("run-submission.js", JS_MIME),
    "/workflow-restore.js": ("workflow-restore.js", JS_MIME),
    "/graph-ports.js": ("graph-ports.js", JS_MIME),
    "/graph-wires.js": ("graph-wires.js", JS_MIME),
    "/node-fields.js": ("node-fields.js", JS_MIME),
    "/node-extensions.js": ("node-extensions.js", JS_MIME),
    "/node-renderer.js": ("node-renderer.js", JS_MIME),
    "/editor-panels.js": ("editor-panels.js", JS_MIME),
    "/system-monitor.js": ("system-monitor.js", JS_MIME),
    "/graph-history.js": ("graph-history.js", JS_MIME),
    "/canvas-view.js": ("canvas-view.js", JS_MIME),
    "/graph-selection.js": ("graph-selection.js", JS_MIME),
    "/canvas-drag.js": ("canvas-drag.js", JS_MIME),
    "/editor-shortcuts.js": ("editor-shortcuts.js", JS_MIME),
    "/canvas-drop.js": ("canvas-drop.js", JS_MIME),
    "/app.js": ("app.js", JS_MIME),
    "/model-manager.js": ("model-manager.js", JS_MIME),
    "/model-manager.css": ("model-manager.css", "text/css; charset=utf-8"),
    "/model-paths.js": ("model-paths.js", JS_MIME),
    "/model-paths.css": ("model-paths.css", "text/css; charset=utf-8"),
    "/custom-nodes-manager.js": ("custom-nodes-manager.js", JS_MIME),
    "/custom-nodes-manager.css": ("custom-nodes-manager.css", "text/css; charset=utf-8"),
    "/updates.js": ("updates.js", JS_MIME),
    "/clusters.js": ("clusters.js", JS_MIME),
    "/groups.js": ("groups.js", JS_MIME),
    "/metanodes.js": ("metanodes.js", JS_MIME),
    "/anaglyph-presets.js": ("anaglyph-presets.js", JS_MIME),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}


def serve_web_asset(handler, path, node_web):
    route = NODE_WEB_ROUTE.fullmatch(unquote(path))
    if route:
        root = node_web.get(route[1])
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
                handler.reply(200, content_type, body)
                return
        handler.json(404, {"error": "Node web resource not found."})
        return
    if path not in EDITOR_ROUTES:
        handler.json(404, {"error": "Resource not found."})
        return
    name, content_type = EDITOR_ROUTES[path]
    handler.reply(200, content_type, (WEB_ROOT / name).read_bytes())
