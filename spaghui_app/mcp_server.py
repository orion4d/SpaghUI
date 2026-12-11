"""Expose the running local SpaghUI instance to a stdio MCP host."""

import argparse
from base64 import b64encode
from contextlib import closing
from http.client import HTTPConnection, HTTPException
import io
import json
from pathlib import Path
import re
from typing import Any
from urllib.parse import quote, urlencode

from mcp.server.mcpserver.exceptions import ToolError

from .app_paths import PROJECT_ROOT
from .launcher import DEFAULT_PORT, port_number, saved_server_port

RUN_ID = re.compile(r"[a-f0-9]{32}")
NODE_ID = re.compile(r"(?:[a-zA-Z0-9_-]{1,48}/){0,8}[a-zA-Z0-9_-]{1,48}")
MAX_API_BODY = 16 * 1024 * 1024


class APIError(ToolError):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


def json_body(body):
    try:
        return json.loads(body)
    except (ValueError, UnicodeError) as exc:
        raise APIError("SpaghUI returned invalid JSON.") from exc


def request(port, path, *, method="GET", payload=None, timeout=15):
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    try:
        with closing(HTTPConnection("127.0.0.1", port, timeout=timeout)) as connection:
            connection.request(method, path, body=body, headers=headers)
            with connection.getresponse() as response:
                raw = response.read(MAX_API_BODY + 1)
                status = response.status
                media_type = response.headers.get_content_type()
    except (OSError, HTTPException) as exc:
        raise APIError("SpaghUI did not respond. Check the app and its queue before retrying.") from exc
    if len(raw) > MAX_API_BODY:
        raise APIError("The response is too large for MCP. Open the result in SpaghUI.")
    if not 200 <= status < 300:
        message = f"SpaghUI returned HTTP {status}."
        if media_type == "application/json":
            details = json_body(raw)
            if isinstance(details, dict) and isinstance(details.get("error"), str):
                message = details["error"]
        raise APIError(message, status)
    return media_type, raw


def api_json(port, path, *, method="GET", payload=None, timeout=15):
    media_type, body = request(port, path, method=method, payload=payload, timeout=timeout)
    if media_type != "application/json":
        raise APIError("SpaghUI returned an unexpected response.")
    return json_body(body)


def find_instance(requested):
    candidates = [requested] if requested is not None else [saved_server_port(), DEFAULT_PORT]
    for port in dict.fromkeys(candidates):
        if port is None:
            continue
        try:
            status = api_json(port, "/api/mcp", timeout=3)
            project = Path(status.get("projectRoot", ""))
            if (type(status.get("enabled")) is bool and project.is_absolute()
                    and project.resolve() == PROJECT_ROOT):
                return port, status["enabled"]
        except (APIError, AttributeError, OSError, TypeError, ValueError):
            continue
    return None


def load_workflow(port, name, folder):
    return api_json(port, "/api/mcp/workflows?" + urlencode({"folder": folder, "name": name}))


def graph_nodes(workflow, prefix=""):
    for node in workflow["nodes"]:
        qualified_id = prefix + node["id"]
        yield qualified_id, node
        if node["type"] == "cluster":
            yield from graph_nodes(node["graph"], qualified_id + "/")


def run_path(run_id):
    if not RUN_ID.fullmatch(run_id):
        raise APIError("Use the job ID returned by run_workflow or shown by a connected client.")
    return f"/api/mcp/runs/{run_id}"


def summarize_run(status):
    return {key: status[key] for key in ("id", "label", "state", "progress", "progressNode",
                                         "batch", "targets", "saved", "error") if key in status}


def create_server(requested_port=None):
    from mcp.server import MCPServer
    from mcp.types import ImageContent, TextContent, ToolAnnotations
    from PIL import Image, UnidentifiedImageError

    server = MCPServer(
        "SpaghUI",
        instructions=(
            "Control the running local SpaghUI installation. Browse saved workflows by folder, use "
            "inspect_workflow to see their nodes, submit a job with run_workflow, then poll get_run_status "
            "before requesting get_run_result. Jobs use the same queue as the SpaghUI editor."
        ),
    )
    read_only = ToolAnnotations(read_only_hint=True, open_world_hint=False)

    def port():
        instance = find_instance(requested_port)
        if instance is None:
            raise APIError("Start or restart this installation of SpaghUI, then try again.")
        running, enabled = instance
        if not enabled:
            raise APIError("MCP is disabled. Open MCP in the SpaghUI toolbar to enable it.")
        return running

    @server.tool(title="Check SpaghUI connection", annotations=read_only)
    def get_spaghui_status() -> dict[str, Any]:
        """Check whether SpaghUI is running and MCP access is enabled."""
        instance = find_instance(requested_port)
        if instance is None:
            return {"connected": False, "enabled": False, "message": "Start or restart SpaghUI."}
        running, enabled = instance
        return {"connected": True, "enabled": enabled, "url": f"http://127.0.0.1:{running}"}

    @server.tool(title="Find SpaghUI nodes", annotations=read_only)
    def list_nodes(query: str = "", offset: int = 0, limit: int = 50) -> dict[str, Any]:
        """Search the installed node catalog by name, type, or category."""
        if offset < 0 or not 1 <= limit <= 100:
            raise APIError("Use an offset of zero or more and a limit from 1 to 100.")
        nodes = api_json(port(), "/api/mcp/nodes")
        needle = query.strip().casefold()
        matches = []
        for kind, spec in sorted(nodes.items(), key=lambda item: (item[1]["name"].casefold(), item[0])):
            name, category = spec["name"], spec["category"]
            if any(needle in value.casefold() for value in (kind, name, category)):
                matches.append({"type": kind, "name": name, "category": category})
        return {"total": len(matches), "nodes": matches[offset:offset + limit]}

    @server.tool(title="Browse saved workflows", annotations=read_only)
    def list_workflows(folder: str = "") -> dict[str, Any]:
        """List workflows and subfolders in a folder relative to the SpaghUI workflow directory."""
        return api_json(port(), "/api/mcp/workflows?" + urlencode({"folder": folder}))

    @server.tool(title="Inspect a saved workflow", annotations=read_only)
    def inspect_workflow(name: str, folder: str = "") -> dict[str, Any]:
        """List the nodes of a saved workflow, including IDs for targeted runs."""
        running = port()
        saved = load_workflow(running, name, folder)
        catalog = api_json(running, "/api/mcp/nodes")
        nodes = []
        for node_id, node in graph_nodes(saved["workflow"]):
            kind = node["type"]
            definition = catalog.get(kind, {})
            nodes.append({"id": node_id, "type": kind, "name": definition.get("name", kind),
                          "outputs": definition.get("outputs", []), "mode": node.get("mode")})
        return {"name": saved["name"], "folder": saved["folder"], "nodes": nodes}

    @server.tool(title="Queue a SpaghUI workflow",
                 annotations=ToolAnnotations(read_only_hint=False, destructive_hint=True,
                                             idempotent_hint=False, open_world_hint=True))
    def run_workflow(name: str, folder: str = "", target_node: str | None = None,
                     output: str | None = None) -> dict[str, Any]:
        """Queue a saved workflow. With no target, run its normal outputs and save configured files.
        With a target node, return a preview of that node and optionally select one output port.
        """
        if target_node is None and output is not None:
            raise APIError("Choose a target node to select one of its outputs.")
        running = port()
        saved = load_workflow(running, name, folder)
        if target_node is not None and not any(
            node_id == target_node for node_id, _ in graph_nodes(saved["workflow"])
        ):
            raise APIError("Target node not found. Use inspect_workflow for valid IDs.")
        run = api_json(running, "/api/mcp/runs", method="POST", payload={
            "workflow": saved["workflow"],
            "label": saved["name"] + " · MCP",
            "all": target_node is None,
            "target": target_node,
            "output": output,
            "preview": True,
        })
        return summarize_run(run)

    @server.tool(title="Check a SpaghUI job", annotations=read_only)
    def get_run_status(run_id: str) -> dict[str, Any]:
        """Return the state, progress, result node IDs, and output filenames for a job."""
        path = run_path(run_id)
        return summarize_run(api_json(port(), path))

    @server.tool(title="Get a SpaghUI result", annotations=read_only)
    def get_run_result(run_id: str, target_node: str | None = None) -> list[ImageContent | TextContent]:
        """Get the image preview or JSON value for one result node of a job."""
        path = run_path(run_id)
        running = port()
        run = api_json(running, path)
        targets = run.get("targets", [])
        if target_node is None:
            if len(targets) != 1:
                return [TextContent(type="text", text=json.dumps({
                    "state": run["state"], "targets": targets,
                    "message": "Choose a target node." if targets else "No result is available yet.",
                }, ensure_ascii=False))]
            target_node = targets[0]
        if target_node not in targets or not NODE_ID.fullmatch(target_node):
            raise APIError("This result is unavailable. Check get_run_status for the current result node IDs.")
        result_path = path + "/result/" + quote(target_node, safe="")
        media_type, body = request(running, result_path)
        if media_type == "application/json":
            return [TextContent(type="text", text=json.dumps(json_body(body), ensure_ascii=False))]
        if media_type == "image/png":
            try:
                with Image.open(io.BytesIO(body), formats=("PNG",)) as image:
                    image.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
                    preview = image.convert("RGBA" if image.has_transparency_data else "RGB")
                    preview.info.clear()
                    buffer = io.BytesIO()
                    preview.save(buffer, format="PNG")
            except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
                raise APIError("SpaghUI returned an unreadable image.") from exc
            return [ImageContent(type="image", mime_type="image/png",
                                 data=b64encode(buffer.getvalue()).decode("ascii"))]
        return [TextContent(type="text", text=f"{media_type} result available in the SpaghUI queue.")]

    @server.tool(title="Stop a SpaghUI job",
                 annotations=ToolAnnotations(read_only_hint=False, destructive_hint=True,
                                             idempotent_hint=True, open_world_hint=False))
    def stop_run(run_id: str) -> dict[str, Any]:
        """Cancel a queued job or request a stop at the next checkpoint of an active job."""
        path = run_path(run_id)
        running = port()
        run = api_json(running, path)
        if run["state"] == "queued":
            try:
                api_json(running, f"/api/mcp/queue/{run_id}/cancel", method="POST")
            except APIError as exc:
                # The worker may have dequeued the job between the two requests.
                run = api_json(running, path)
                if exc.status != 400 or run["state"] == "queued":
                    raise
            else:
                run = api_json(running, path)
        if run["state"] in {"running", "pausing", "paused"}:
            run = api_json(running, path + "/stop", method="POST")
        return summarize_run(run)

    return server


def main(argv=None):
    parser = argparse.ArgumentParser(prog="app.py --mcp", description=__doc__)
    parser.add_argument("--port", type=port_number, help="Override discovery of the running SpaghUI port.")
    options = parser.parse_args(argv)
    if options.port == 0:
        parser.error("--port must identify an existing server (1 to 65535).")
    create_server(options.port).run(transport="stdio")
    return 0

