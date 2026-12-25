"""Read run status/results and prepare batch requests without starting workers."""
from copy import deepcopy
import re
from urllib.parse import unquote


RUN_ROUTE = re.compile(r"/api/runs/([a-f0-9]{32})(?:/(pause|resume|stop|result/((?:[a-zA-Z0-9_-]{1,48}/){0,8}[a-zA-Z0-9_-]{1,48})))?")


def handle_get(handler, path, runs, *, mcp):
    if path == "/api/runs/current":
        handler.json(200, runs.current_status())
        return True
    if path == "/api/queue":
        handler.json(200, runs.queue_status())
        return True
    route = RUN_ROUTE.fullmatch(unquote(path))
    if route and (route[2] is None or route[3] is not None):
        run = runs.find(route[1])
        if run is not None and route[2] is None:
            status = run.status()
            report = getattr(run, "mcp_report", None)
            if report and status["state"] == "completed":
                report.add_to(status, mcp=mcp)
            handler.json(200, status)
        elif run is not None and (result := run.result(route[3])) is not None:
            content_type, body, headers = result
            handler.reply(200, content_type, body, headers)
        else:
            handler.json(404, {"error": "Run or result not found."})
        return True
    return False


def prepare_jobs(request, indexed, prepare_node_parameters):
    """Advance queue controls once per job, keeping previous snapshots intact."""
    from nodes.seed import queued_seed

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
    return jobs, label


def reply_submitted(handler, runs, jobs):
    submitted = [{**run.status(), "queuedSeeds": job["_queued_seeds"],
                  "queuedParams": job["_queued_parameters"]}
                 for run, job in zip(runs, jobs, strict=True)]
    handler.json(201, {"jobs": submitted} if len(jobs) > 1 else submitted[0])
