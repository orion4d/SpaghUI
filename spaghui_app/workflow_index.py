"""Build a scoped node index from a workflow and the active node catalog."""
from dataclasses import replace
from math import isfinite
import re

from nodes import Node
from nodes.cluster import TYPES as CLUSTER_TYPES
from spaghui_app.graph_traversal import connection


IDENTIFIER = re.compile(r"[a-zA-Z0-9_-]{1,48}")
CLUSTER_PORTS = {"cluster_input", "cluster_output"}
CLUSTER_KINDS = dict(CLUSTER_TYPES)
CLUSTER_WIDGETS = {"number", "text", "boolean", "color"}


def node_type(node, catalog):
    kind = node.get("type")
    if isinstance(kind, str) and kind.startswith("resize_") and kind not in catalog:
        # Previously exported percentage/absolute resize nodes retain these six control IDs.
        params = node.get("params")
        if isinstance(params, dict) and set(catalog["resize_advanced"].fields) <= params.keys():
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


def index_workflow(workflow, catalog, *, allow_missing=False):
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
            kind, mode = node_type(node, catalog), node.get("mode")
            params, links = node.get("params", {}), node.get("inputs", {})
            if (not isinstance(kind, str) or not IDENTIFIER.fullmatch(kind) or mode not in (None, "mute", "bypass")
                    or not isinstance(params, dict) or not isinstance(links, dict)):
                raise ValueError("Invalid node or parameters.")
            node_id = prefix + short_id
            x, y = node.get("x"), node.get("y")
            if kind not in CLUSTER_PORTS and mode is None and type(x) in (int, float) and type(y) in (int, float):
                if any(left <= x < left + width and top <= y < top + height for left, top, width, height in regions):
                    mode = "bypass"
            definition = catalog.get(kind)
            if definition is None:
                if not allow_missing:
                    raise ValueError(f"Node missing: {kind}. Install or enable its pack and restart SpaghUI.")
                # Validation only: never registered in catalog or used for execution.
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
