"""Local rendezvous for MCP commands and editors sharing their live state."""

from dataclasses import dataclass, field
import json
import re
from threading import Condition
from time import monotonic, time
from uuid import uuid4


PREFIX = "/api/mcp/editor/"
LIMITS = {"poll": 8192, "command": 1024 * 1024, "reply": 4 * 1024 * 1024}
ACTIONS = {"list_tabs", "select_tab", "open_workflow", "new_tab", "inspect_tab",
           "edit_tab", "undo_edit", "run_tab", "describe_node", "focus_node",
           "inspect_creaprompt", "manage_creaprompt_preset", "inspect_extender", "set_extender_mode",
           "new_extender_project"}
NO_EDITOR = "Open the SpaghUI editor in your browser and wait for MCP Live."


class EditorError(Exception):
    def __init__(self, message, status=409):
        super().__init__(message)
        self.status = status


@dataclass
class _Call:
    payload: dict
    deadline: float
    id: str = field(default_factory=lambda: uuid4().hex)
    dispatched: bool = False
    result: dict | None = None
    error: str | None = None


@dataclass
class _Editor:
    info: dict
    last_seen: float
    polling: bool = False
    pending: _Call | None = None


class EditorBridge:
    """One outstanding call per window. Never replay a possibly applied edit."""

    def __init__(self, enabled, *, poll_seconds=4, command_seconds=12, lease_seconds=8):
        self.enabled = enabled
        self.poll_seconds = poll_seconds
        self.command_seconds = command_seconds
        self.lease_seconds = lease_seconds
        self.changed = Condition()
        self.editors = {}

    def reset(self):
        with self.changed:
            self.editors.clear()
            self.changed.notify_all()

    def post(self, handler, path, length):
        # Handler.check_host has already checked Host and any supplied Origin.
        # The stdio client never has an Origin; only the UI can poll and reply.
        route = path.removeprefix(PREFIX)
        headers = handler.headers
        if route not in LIMITS:
            handler.json(404, {"error": "Unknown MCP editor endpoint."})
            return
        origin = headers.get("Origin")
        valid_origin = (origin is None and "Sec-Fetch-Site" not in headers if route == "command"
                        else origin == f"http://{headers.get('Host')}")
        if (handler.client_address[0] != "127.0.0.1" or not valid_origin
                or headers.get("X-SpaghUI-Editor") != "1"):
            handler.json(403, {"error": "Local MCP editor access only."})
            return
        if headers.get_content_type() != "application/json" or not 0 < length <= LIMITS[route]:
            handler.json(400, {"error": "Invalid MCP editor request type or size."})
            return
        try:
            payload = json.loads(handler.rfile.read(length))
            # Reject non-finite numbers before transferring a request to a browser.
            if not isinstance(payload, dict):
                raise ValueError
            json.dumps(payload, allow_nan=False)
        except (ValueError, RecursionError):
            handler.json(400, {"error": "Invalid MCP editor JSON."})
            return
        try:
            response = self.request(route, payload)
        except EditorError as exc:
            handler.json(exc.status, {"error": str(exc)})
        else:
            handler.json(200, response)

    def request(self, route, payload):
        with self.changed:
            if not self.enabled():
                raise EditorError("MCP is disabled. Enable MCP access in SpaghUI.", 403)
            cutoff = monotonic() - self.lease_seconds
            for key, editor in list(self.editors.items()):
                if not editor.polling and editor.pending is None and editor.last_seen < cutoff:
                    del self.editors[key]
            key = payload.get("editor_id")
            if route == "command" and key in (None, ""):
                if payload.get("action") == "list_editors":
                    return {"editors": [editor.info for editor in self.editors.values()]}
                if not self.editors:
                    raise EditorError(NO_EDITOR)
                if len(self.editors) != 1:
                    raise EditorError("Multiple editors are sharing. List editors and specify editor_id.")
                key = next(iter(self.editors))
            if not isinstance(key, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", key):
                raise EditorError("Invalid editor_id.", 400)
            if route == "poll":
                return self._poll(key, payload)
            editor = self.editors.get(key)
            if editor is None:
                raise EditorError("This editor is no longer sharing. List editors again.")
            if route == "reply":
                return self._reply(editor, payload)
            return self._command(key, editor, payload)

    def _poll(self, key, payload):
        if payload.get("closed") is True:
            self.editors.pop(key, None)
            self.changed.notify_all()
            return {}
        title = payload.get("title", "")
        if not isinstance(title, str) or any(type(payload.get(k)) is not bool for k in ("visible", "focused")):
            raise EditorError("Expected visible, focused and optional title.", 400)
        if key not in self.editors and len(self.editors) >= 16:
            raise EditorError("Too many shared editors.", 429)
        editor = self.editors.setdefault(key, _Editor({}, monotonic()))
        if editor.polling:
            raise EditorError("This editor is already polling.")
        editor.info = {"editor_id": key, "title": title[:200],
                       "visible": payload["visible"], "focused": payload["focused"]}
        editor.polling = True
        try:
            self.changed.wait_for(lambda: self.editors.get(key) is not editor or
                                  (editor.pending is not None and not editor.pending.dispatched),
                                  self.poll_seconds)
            if self.editors.get(key) is not editor:
                return {"closed": True}
            call = editor.pending
            if call is None or call.dispatched or call.deadline <= monotonic():
                return {}
            call.dispatched = True
            return {"command_id": call.id, "command": call.payload,
                    "expires_at": int((time() + call.deadline - monotonic()) * 1000)}
        finally:
            editor.last_seen = monotonic()
            editor.polling = False

    def _command(self, key, editor, payload):
        action = payload.get("action")
        if not isinstance(action, str) or action not in ACTIONS:
            raise EditorError("Unknown MCP editor action.", 400)
        if editor.pending is not None:
            raise EditorError("Wait for the previous command in this editor.")
        call = _Call(payload, monotonic() + self.command_seconds)
        editor.pending = call
        self.changed.notify_all()
        try:
            self.changed.wait_for(lambda: editor.pending is not call or self.editors.get(key) is not editor,
                                  self.command_seconds)
            if call.error is not None:
                raise EditorError(call.error)
            if call.result is not None:
                return call.result
            if call.dispatched:
                raise EditorError("Editor reply lost. Check the tab and queue before retrying.", 504)
            raise EditorError("Editor did not receive the command. Refresh the SpaghUI page and try again.", 504)
        finally:
            if editor.pending is call:
                editor.pending = None

    def _reply(self, editor, payload):
        call = editor.pending
        if (call is None or not call.dispatched or call.id != payload.get("command_id")
                or call.deadline <= monotonic()):
            raise EditorError("Unknown or expired editor command.")
        result, error = payload.get("result"), payload.get("error")
        if isinstance(error, str) and error and result is None:
            call.error = error[:2048]
        elif isinstance(result, dict) and error is None:
            call.result = result
        else:
            raise EditorError("Expected one editor result or error.", 400)
        editor.pending = None
        editor.last_seen = monotonic()
        self.changed.notify_all()
        return {}
