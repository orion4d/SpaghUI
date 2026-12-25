"""Read-only editor status, console history and resource gauges."""
from urllib.parse import parse_qs


def handle_get(handler, path, query_string, *, root, backend, history, usage):
    if path == "/api/status":
        handler.json(200, {**backend(), "editorProtocol": 3, "projectRoot": str(root)})
        return True
    if path == "/api/logs":
        try:
            after = max(0, int(parse_qs(query_string, max_num_fields=1).get("after", ["0"])[0]))
        except ValueError:
            handler.json(400, {"error": "Invalid console cursor."})
        else:
            handler.json(200, history.since(after))
        return True
    if path == "/api/resources":
        handler.json(200, usage())
        return True
    return False
