"""Evaluate an indexed graph without depending on the HTTP server or job queue."""
from functools import lru_cache
from time import perf_counter
from uuid import uuid4

from PIL import Image

import imaging
import node_extensions
import preview_cache
from color_models import display_image
from graph_values import InactiveOutput, Series, resolve_output
from nodes import english_label
from spaghui_app import graph_cache, graph_inputs
from spaghui_app.graph_traversal import validate_acyclic


def evaluate(workflow, target, output, *, indexed, model_path, public_workflow, cached_outputs, store_outputs,
             checkpoint, execution_number, multiple, skip_inactive, seed_updates, queued_seeds, on_step,
             on_progress, on_item, on_batch, on_value, on_editor_result, controls_only, preview_only):
    """Keep traversal state local to one evaluation, including any deferred Series callbacks."""
    validate_acyclic(indexed)
    completed, timings = {}, []
    resolver = graph_inputs.GraphInputs(indexed)
    scope = uuid4().hex

    @lru_cache(maxsize=1)
    def cache_namespace():
        return preview_cache.namespace(workflow)

    @lru_cache(maxsize=1)
    def embedded_workflow():
        return public_workflow(workflow, {**(queued_seeds or {}), **(seed_updates or {})})

    @lru_cache(maxsize=1)
    def parameter_signature():
        return graph_cache.parameter_signature(indexed)

    def visit(node_id):
        if node_id in completed:
            return completed[node_id]

        node = indexed[node_id]
        kind = node["type"]
        definition = node["_definition"]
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
        params = graph_inputs.node_parameters(node_id, node, seed_updates, queued_seeds)

        def get_input(port):
            if port not in inputs:
                inputs[port] = resolver.resolve_input(node_id, definition, port, links.get(port), visit)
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
                # Editor input resolution returns a JSON snapshot, not a rendered image.
                if kind == "output" and not preview_only:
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
                model_args["read_parameter"] = lambda alias, field: resolver.read_parameter(node["_scope"], alias, field)
            lengths = {value.length for _, value in inputs.values() if isinstance(value, Series)}
            if len(lengths) > 1 and not definition.collects:
                raise ValueError("Connected sequences must have the same length.")
            volatile = definition.volatile(params) if callable(definition.volatile) else definition.volatile
            dynamic = bool(lengths or definition.lazy_ports or volatile)
            key = graph_cache.output_key(
                kind, params, inputs, identity, model_args.get("execution_number"),
                context=(cache_namespace(), node_id) if definition.uses_node_context else None,
                dynamic_scope=(scope, node_id) if dynamic else None,
                signature=parameter_signature() if definition.reads_parameters else None,
            )
        except (ValueError, RuntimeError, OSError, OverflowError) as exc:
            raise ValueError(f"{kind} [{node_id}] · {exc}") from exc

        mapped = bool(lengths and not definition.collects)
        read_only = controls_only or preview_only
        outputs = cached_outputs(key, read_only=read_only)
        if outputs is not None:
            step["cached"] = True
        elif mapped:
            length = lengths.pop()
            maxsize = None if kind == "super_saver" and on_item is None else 1
            one = lru_cache(maxsize=maxsize)(lambda index: calculate(model_args, length, index))
            outputs = {port: Series(length, lambda index, port=port: resolve_output(one(index)[port]))
                       for port, _ in definition.outputs}
        else:
            outputs = calculate(model_args)
            if not read_only and not definition.terminal and not dynamic:
                store_outputs(key, outputs)
        completed[node_id] = key, outputs
        timings.append(step)
        if on_step and not (on_item is not None and mapped):
            on_step(name, step)
        if checkpoint:
            checkpoint()
        return completed[node_id]

    if multiple:
        values = {}
        inactive = None
        # Display nodes first: their value can be shown while the other targets compute.
        for node_id in sorted(target, key=lambda node_id: indexed.get(node_id, {}).get("_definition") is None
                              or indexed[node_id]["_definition"].editor != "display"):
            try:
                values[node_id] = resolver.result(node_id, output, visit)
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
    return resolver.result(target, output, visit), timings
