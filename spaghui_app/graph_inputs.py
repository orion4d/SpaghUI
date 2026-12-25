"""Resolve graph inputs and parameters within a single evaluation."""
from graph_values import InactiveOutput, Series, check_type, kind_of, resolve_output
from local_nodes import _argument
from nodes import english_label
from nodes.color import process as color_value
from spaghui_app.graph_traversal import connection


def node_parameters(node_id, node, seed_updates, queued_seeds):
    """Apply queued or auto-advanced seeds without editing the indexed workflow."""
    kind = node["type"]
    params = node.get("params", {})
    if kind == "random_number" and seed_updates is not None and not node.get("inputs", {}).get("seed"):
        from nodes.random_number import next_seed

        fields = node["_definition"].fields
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
    return params


class GraphInputs:
    """Resolve links on demand, delegating active nodes to the evaluator's visit callback."""

    def __init__(self, indexed):
        self.indexed = indexed
        self.bypassed = {}

    def read_parameter(self, prefix, alias, field):
        node = self.indexed.get(prefix + alias)
        if node is None:
            matches = [node for node in self.indexed.values() if node["_scope"] == prefix and node["type"] == alias]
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

    def resolve_input(self, node_id, definition, port, reference, visit):
        if reference is None and port in definition.optional_ports:
            return None, None
        source_id, source_port = connection(reference)
        if not isinstance(source_id, str) or source_id not in self.indexed:
            raise ValueError(f"{english_label(definition.name)} [{node_id}] · Connect the {english_label(dict(definition.ports)[port])} input.")
        source_node = self.indexed[source_id]
        source = source_node["_definition"]
        if (source.terminal or source_node["type"] == "cluster_output" or
                not isinstance(source_port, str) or source_port not in dict(source.outputs)):
            raise ValueError(f"{english_label(definition.name)} [{node_id}] · Output port not found.")
        accepted = definition.accepted_port_types.get(port, (definition.port_types.get(port, "image"),))
        source_type = source.output_types.get(source_port, "image")
        if source_type != "any" and "any" not in accepted and source_type not in accepted:
            raise ValueError(f"{english_label(definition.name)} [{node_id}] · Incompatible port types.")
        try:
            key, value = self.fetch_output(source_id, source_port, visit)
        except InactiveOutput:
            if port in definition.optional_ports:
                return None, None
            raise
        if value is None and port not in definition.optional_ports:
            raise ValueError(f"{english_label(definition.name)} [{node_id}] · The connected output contains no value.")
        if source_type == "any" and "any" not in accepted:
            value = check_type(value, accepted)
        return (key, source_port), value

    def fetch_output(self, node_id, port, visit):
        node = self.indexed[node_id]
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
                return self.fetch_output(node["_outputs"][port], "out", visit)
            key, outputs = visit(node_id)
            return key, resolve_output(outputs[port])
        slot = (node_id, port)
        if slot in self.bypassed:
            return self.bypassed[slot]
        expected = definition.output_types.get(port, "image")
        candidates = sorted(definition.ports, key=lambda entry: entry[0] != port)
        for input_port, _ in candidates:
            source = node.get("inputs", {}).get(input_port)
            source_id, source_port = connection(source)
            if not isinstance(source_id, str) or source_id not in self.indexed or not isinstance(source_port, str):
                continue
            source_type = self.indexed[source_id]["_definition"].output_types.get(source_port, "image")
            if expected != "any" and source_type not in (expected, "any"):
                continue
            try:
                key, value = self.resolve_input(node_id, definition, input_port, source, visit)
            except InactiveOutput:
                continue
            if value is None or (expected != "any" and not isinstance(value, Series) and kind_of(value) != expected):
                continue
            if expected != "any" and isinstance(value, Series):
                value = check_type(value, (expected,))
            self.bypassed[slot] = (("bypass", key), value)
            return self.bypassed[slot]
        raise InactiveOutput(f"{english_label(definition.name)} is bypassed and has no compatible input for this output.")

    def result(self, node_id, port, visit):
        if not isinstance(node_id, str) or node_id not in self.indexed:
            raise ValueError("Target node not found.")
        definition = self.indexed[node_id]["_definition"]
        if not definition.outputs:
            raise ValueError("This node has no runnable output.")
        if port is None:
            port = definition.outputs[0][0]
        if not isinstance(port, str) or port not in dict(definition.outputs):
            raise ValueError("Output port not found.")
        return self.fetch_output(node_id, port, visit)[1]
