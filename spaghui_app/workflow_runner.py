"""Plan and execute one queued workflow under the server's shared run lock."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from PIL import Image

import preview_cache
from execution import RunStopped
from graph_values import Series
from media_files import commit as commit_exports, exports
from spaghui_app import mcp_results
from spaghui_app.graph_traversal import planned_nodes
from spaghui_app.run_results import result_payload
from studio_log import log


def _targets(indexed, payload, all_outputs):
    """Only automatically selected terminals may silently skip inactive branches."""
    scope = payload.get("scope", "")
    if not isinstance(scope, str) or (scope and indexed.get(scope, {}).get("type") != "cluster"):
        raise ValueError("Target cluster not found.")
    prefix = scope + "/" if scope else ""
    terminals = []
    if all_outputs:
        for node in indexed.values():
            definition = node["_definition"]
            if not node["_scope"].startswith(prefix) or node["_disabled"] or node["mode"]:
                continue
            inputs = node["inputs"]
            if node["type"] in {"lut_generator", "image_comparer"} and any(
                not inputs.get(port) for port, _ in definition.ports if port not in definition.optional_ports
            ):
                continue
            if node["type"] == "save_image" and not inputs.get("image"):
                continue
            if node["type"] == "super_saver" and str(node.get("params", {}).get("txt", "")).strip():
                terminals.append(node)
                continue
            if definition.run_target and definition.editor not in {"display", "super-saver"}:
                terminals.append(node)
                continue
            if (definition.terminal or definition.run_target) and isinstance(inputs, dict) and any(
                inputs.get(port) for port, _ in definition.ports
            ):
                terminals.append(node)
    if terminals:
        return [node["id"] for node in terminals], True
    return [payload.get("target")], False


def execute_run(run, payload, *, run_lock, index_workflow, evaluate, public_workflow,
                mcp_enabled, output_dir, tmp_dir):
    started = perf_counter()
    job = run.id[:8]
    log.info("Job %s started · %s", job, run.label)

    def report_step(name, entry):
        run.complete_node(entry["id"])
        duration = "cached" if entry["cached"] else f"{entry['ms']:.1f} ms"
        log.info("Job %s · %s [%s] · %s", job, name, entry["id"], duration)

    try:
        with run_lock:
            run.checkpoint()
            workflow = payload.get("workflow")
            indexed = index_workflow(workflow)
            all_outputs = payload.get("all") is True
            targets, skip_inactive = _targets(indexed, payload, all_outputs)
            target_output = None if all_outputs else payload.get("output")
            run.start_progress(planned_nodes(indexed, targets, target_output))
            log.info("Job %s · %d node(s), %d target(s)", job, len(indexed), len(targets))
            results, timings, saved = {}, {}, []
            report = mcp_results.Report(output_dir) if mcp_enabled() else None
            seed_updates = {}
            clipboard_value = None
            def image_workflow():
                return public_workflow(workflow, {**payload.get("_queued_seeds", {}), **seed_updates})

            tmp_dir.mkdir(parents=True, exist_ok=True)
            replace = set()
            image_names = {}
            with (TemporaryDirectory(prefix="run-", dir=tmp_dir) as directory,
                  exports(Path(directory), destination=output_dir if all_outputs else None, replace=replace,
                          workflow=image_workflow, image_names=image_names)):
                staging = Path(directory)
                writers = {}

                def start_item(index, total):
                    run.start_batch_item(index, total)
                    if total > 1:
                        log.info("Job %s · image %d/%d", job, index + 1, total)

                def receive_item(values, index, lengths):
                    nonlocal clipboard_value
                    previews = {}
                    for target, value in values.items():
                        node = indexed[target]
                        definition = node["_definition"]
                        if isinstance(value, Series) and value.length == 0 and definition.editor == "preview":
                            preview_cache.clear(preview_cache.namespace(workflow), target)
                            value = preview_cache.BatchPreview(None, 0)
                        if definition.editor == "preview" and lengths[target] > 1 and isinstance(value, Image.Image):
                            if target not in writers:
                                writers[target] = preview_cache.BatchWriter(
                                    preview_cache.namespace(workflow), target, lengths[target])
                            value = writers[target].append(value, image_workflow())
                        if node["type"] == "copy_to_clipboard":
                            if isinstance(value, Series):
                                value = value.item(value.length - 1) if value.length else None
                            clipboard_value = value
                        result = result_payload(value, payload.get("preview") is not False, comparison_files=True,
                                                workflow=image_workflow())
                        results[target] = result
                        if definition.editor in {"preview", "image-compare"}:
                            previews[target] = result
                        run.complete_node(target)
                    if all_outputs:
                        # Each completed image is durable before the next image starts.
                        with run.condition:
                            run.checkpoint()
                            published = commit_exports(staging, output_dir, replace, image_names=image_names)
                            saved.extend(published.values())
                            run.publish_files(published.values())
                        for file in published.values():
                            log.info("Job %s saved · %s", job, file)
                        for target in values:
                            kind, body, _ = results[target]
                            if kind.startswith("application/json"):
                                value = json.loads(body).get("value")
                                if isinstance(value, str) and value in published:
                                    results[target] = result_payload(published[value], True)
                    for target, result in previews.items():
                        run.publish_preview(target, result)

                def publish_display(target, value):
                    # Show a display node's value as soon as it is known, before the rest of the run.
                    # A sequence may still be computing item by item: it is shown at the end.
                    if indexed[target]["_definition"].editor != "display" or isinstance(value, Series):
                        return
                    run.publish_preview(target, result_payload(value, payload.get("preview") is not False))

                values, timing = evaluate(workflow, targets, target_output, checkpoint=run.checkpoint,
                                          execution_number=run.number, multiple=True, skip_inactive=skip_inactive,
                                          indexed=indexed, seed_updates=seed_updates if all_outputs else None,
                                          queued_seeds=payload.get("_queued_seeds"), on_step=report_step,
                                          on_progress=run.report_progress, on_item=receive_item, on_batch=start_item,
                                          on_value=publish_display, on_editor_result=report.collect if report else None)
                for step in timing:
                    previous = timings.get(step["id"])
                    if previous is None or previous["cached"]:
                        timings[step["id"]] = step
                has_exports = all_outputs and any(path.is_file() for path in staging.rglob("*"))
                if has_exports or clipboard_value is not None:
                    run.begin_save()
                if clipboard_value is not None:
                    from nodes.copy_to_clipboard import copy
                    copy(clipboard_value)
                if has_exports:
                    published = commit_exports(staging, output_dir, replace, image_names=image_names)
                    saved.extend(published.values())
                    for target, (kind, body, headers) in results.items():
                        if kind.startswith("application/json"):
                            value = json.loads(body).get("value")
                            if isinstance(value, str) and value in published:
                                results[target] = result_payload(published[value], True)
                if not has_exports and clipboard_value is None:
                    run.checkpoint()
            run.mcp_report = report
            run.finish("completed", results=results, timings=list(timings.values()), saved=saved,
                       copied=clipboard_value is not None, seeds=seed_updates)
            log.info("Job %s %s in %.2f s", job, run.state, perf_counter() - started)
    except RunStopped:
        run.finish("stopped")
        log.info("Job %s stopped after %.2f s", job, perf_counter() - started)
    except (ValueError, RuntimeError, OSError, OverflowError, Image.DecompressionBombError) as exc:
        run.finish("failed", error=str(exc))
        log.error("Job %s %s after %.2f s · %s", job, run.state, perf_counter() - started, exc)
    except Exception:
        log.exception("Job %s hit an internal error", job)
        run.finish("failed", error="An internal error interrupted the run.")
