"""Resolve connected controls and image inputs for node editors."""
from dataclasses import replace
import json

from PIL import Image

from color_models import display_image
from graph_values import Series
from local_nodes import _argument
import node_extensions
from nodes import NODE_PACKAGES
import preview_cache
from spaghui_app.graph_traversal import validate_acyclic


def _target(indexed, target):
    validate_acyclic(indexed)
    if not isinstance(target, str) or target not in indexed:
        raise ValueError("Node not found.")
    return indexed[target]


def resolve_node_parameters(workflow, target, names, *, indexed, evaluate):
    node = _target(indexed, target)
    if (not isinstance(names, list) or not 1 <= len(names) <= 32 or
            any(not isinstance(key, str) for key in names) or len(set(names)) != len(names)):
        raise ValueError("Choose 1 to 32 node fields.")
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


def resolve_editor_inputs(workflow, target, *, indexed, evaluate):
    node = _target(indexed, target)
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
