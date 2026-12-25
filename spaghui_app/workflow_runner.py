"""Plan and execute one queued workflow under the server's shared run lock."""
from time import perf_counter

from PIL import Image

from execution import RunStopped
from spaghui_app import mcp_results
from spaghui_app.graph_traversal import planned_nodes
from spaghui_app.run_outputs import RunOutputs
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
            timings = {}
            report = mcp_results.Report(output_dir) if mcp_enabled() else None
            seed_updates = {}

            def image_workflow():
                return public_workflow(workflow, {**payload.get("_queued_seeds", {}), **seed_updates})

            outputs = RunOutputs(
                run, indexed, workflow, destination=output_dir, all_outputs=all_outputs,
                preview=payload.get("preview") is not False, image_workflow=image_workflow,
            )
            with outputs.staging(tmp_dir):
                def start_item(index, total):
                    run.start_batch_item(index, total)
                    if total > 1:
                        log.info("Job %s · image %d/%d", job, index + 1, total)

                _, timing = evaluate(
                    workflow, targets, target_output, checkpoint=run.checkpoint,
                    execution_number=run.number, multiple=True, skip_inactive=skip_inactive,
                    indexed=indexed, seed_updates=seed_updates if all_outputs else None,
                    queued_seeds=payload.get("_queued_seeds"), on_step=report_step,
                    on_progress=run.report_progress, on_item=outputs.receive_item, on_batch=start_item,
                    on_value=outputs.publish_display, on_editor_result=report.collect if report else None,
                )
                for step in timing:
                    previous = timings.get(step["id"])
                    if previous is None or previous["cached"]:
                        timings[step["id"]] = step
                outputs.finish()
            run.mcp_report = report
            run.finish("completed", results=outputs.results, timings=list(timings.values()), saved=outputs.saved,
                       copied=outputs.clipboard_value is not None, seeds=seed_updates)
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
