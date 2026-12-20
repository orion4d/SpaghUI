"""Small, per-run MCP summaries. Never read a previous editor cache or scan output folders."""

import json
from math import isfinite
from pathlib import Path

from diffusion.minimax_h3.reference_input import VideoReferenceFile
from studio_log import log


def _numbers(values, limit):
    return [v for v in values if type(v) is int and 1 <= v <= limit]


def _references(item):
    result = {"clip": item["clip"]}
    if "first_source" in item:
        source = item["first_source"]
        result["first_source"] = source if source in ("manual", "previous_clip", "clip0") else None
        result["last_frame"] = item.get("last_frame") is True
        result["guide_count"] = int(item.get("guide_count", 0))
    else:
        for name, limit in (("image_slots", 9), ("video_slots", 3), ("audio_slots", 3)):
            result[name] = _numbers(item.get(name, []), limit)
        result["paired_audio_count"] = int(item.get("paired_audio_count", 0))
    return result


def _generation(node_id, state, params):
    total = int(state["clip_count"])
    generated = _numbers(state["generated"], total)
    entry = {"node_id": node_id, "clip_count": total, "generated": generated,
             "generated_count": len(generated), "interrupted": bool(state.get("checkpoint_interrupted")),
             "clip0": bool(state.get("continue_existing_video"))}
    for key in ("cached_count", "validated_count", "resolved_width", "resolved_height"):
        if type(state.get(key)) is int:
            entry[key] = state[key]
    for key, options in (("run_mode", ("clip_by_clip", "full_batch")), ("generation_mode", ("ref2va", "fl2va"))):
        value = state.get(key, params.get(key))
        if value in options:
            entry[key] = value
    if isinstance(state.get("generated_references"), list):
        entry["used_references"] = [_references(r) for r in state["generated_references"]
                                    if isinstance(r, dict) and r.get("clip") in generated]
    try:
        timeline = json.loads(state.get("clips_json") or "{}")
        clips = timeline.get("clips", []) if isinstance(timeline, dict) else timeline
    except (ValueError, TypeError):
        clips = []
    if isinstance(clips, list) and len(clips) == total and all(isinstance(c, dict) for c in clips):
        if isinstance(timeline, dict) and type(timeline.get("motion_context")) is bool:
            entry["motion_context"] = timeline["motion_context"]
        durations = [{"clip": n, "seconds": clips[n - 1]["duration"]} for n in generated
                     if type(clips[n - 1].get("duration")) in (float, int) and 0 < clips[n - 1]["duration"] <= 3600]
        if durations:
            entry["requested_durations"] = durations
        if entry.get("run_mode") == "clip_by_clip" and len(generated) == 1 and not entry["interrupted"]:
            current = generated[0]
            remaining = [n for n, clip in enumerate(clips, 1) if n != current and not clip.get("validated")]
            if remaining and not clips[current - 1].get("validated"):
                entry["awaiting_validation"] = current
                entry["next_clip"] = remaining[0]
                entry["message"] = (f"Clip {current}/{total} generated. Review it and check Validated in "
                                    f"SpaghUI before running clip {remaining[0]}. Re-running now can replace clip {current}.")
    return entry


def _probe(path):
    # Read the finished container once. A joined preview can differ from the
    # sum of prompt durations, and a final upscale can change the dimensions.
    import cv2
    cap = cv2.VideoCapture(str(path))
    try:
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frames, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), float(cap.get(cv2.CAP_PROP_FPS))
    finally:
        cap.release()
    result = {}
    if width > 0 and height > 0:
        result.update(width=width, height=height)
    if frames > 0 and isfinite(fps) and fps > 0:
        result.update(frames=frames, fps=round(fps, 6), duration_seconds=round(frames / fps, 3))
    return result


def _output(root, value, *, directory=False):
    """Only final artifacts returned by this node, under the public outputs root."""
    if not isinstance(value, (str, Path)) or not value:
        return None
    try:
        path = Path(value)
        if not path.is_absolute() or not path.is_relative_to(root):
            return None
        path = path.resolve(strict=True)
        relative = path.relative_to(root)
        # Users may choose temp or tmp as public export folders. Keep excluding
        # staging files and private editor batches inside those folders.
        if not directory and path.name.casefold() in {"tmp", "temp"}:
            return None
        if not relative.parts or any(
            part.startswith(".") or part.casefold() == "_editor_sync_temp"
            or part.casefold().startswith(("h3_motion_preview_", "editor_sync_"))
            or ".tmp." in part.casefold() or part.casefold().endswith(".tmp")
            for part in relative.parts
        ):
            return None
        if directory:
            return relative.as_posix() if path.is_dir() else None
        if path.is_file() and path.stat().st_size:
            return relative.as_posix()
    except (OSError, RuntimeError, ValueError):
        pass
    return None


def _final_options(root, info, params):
    # A successful Final Decode may retain the native movie after an optional
    # stage fails. Never forward exception text, editor batches or preview URLs.
    warnings = []
    options = {}

    def option(key, prefix, label):
        result = options[key] = {"status": "off" if params.get(key) is False else "unconfirmed"}
        if prefix + "_error" in info:
            result["status"] = "failed"
            warnings.append(f"{label} failed. The video is still available.")
        return result

    relay = option("relayvsr_x2", "relayvsr_x2", "RelayVSR x2")
    if relay["status"] != "failed" and info.get("relayvsr_x2_ready") is True:
        relay["status"] = "ok"
        if type(info.get("relayvsr_x2_reused")) is bool:
            relay["reused"] = info["relayvsr_x2_reused"]

    face = option("face_refine_enabled", "face_refine", "FaceRefine")
    if face["status"] != "failed":
        if info.get("face_refine_ready") is True:
            face["status"] = "ok"
        elif info.get("face_refine_warning") == "Corrected export saved; corrected preview unavailable.":
            # H3 committed the corrected file but could not publish its preview.
            face["status"] = "ok"
            warnings.append("FaceRefine export saved, but the corrected preview is unavailable.")
        elif "face_refine_warning" in info:
            warnings.append("FaceRefine reported a warning. Check the SpaghUI console.")

    project = option("auto_save_project", "project_autosave", "Auto Save Project")
    if project["status"] != "failed" and "project_autosave_path" in info:
        file = _output(root, info["project_autosave_path"])
        if file and file.lower().endswith(".ext"):
            project.update(status="ok", file=file)
        else:
            project["status"] = "unconfirmed"
            warnings.append("Could not verify the project archive under data/outputs.")

    clips = option("save_individual_clips", "individual_clips", "Individual clip export")
    if clips["status"] != "failed" and "individual_clips_dir" in info:
        directory = _output(root, info["individual_clips_dir"], directory=True)
        count = info.get("individual_clips_count")
        if directory and type(count) is int and count > 0:
            clips.update(status="ok", directory=directory, count=count)
        else:
            clips["status"] = "unconfirmed"
            warnings.append("Could not verify the individual clip export under data/outputs.")
    return options, warnings


class Report:
    def __init__(self, outputs):
        self.outputs = outputs
        self.extenders = []
        self.videos = []

    def collect(self, node_id, context, outputs):
        # Called only for executed nodes. A cache hit must not replay old generation events.
        ui = context.ui
        if not isinstance(ui, dict):
            return
        try:
            if ui.get("h3_extender_state"):
                self.extenders.append(_generation(node_id, ui["h3_extender_state"][0], context.params))
            if ui.get("h3_preview_info"):
                info = ui["h3_preview_info"][0]
                for value in outputs.values():
                    if isinstance(value, VideoReferenceFile):
                        self._video(node_id, info, value.path, getattr(context, "params", None) or {})
        except Exception:
            # Optional metadata can never turn a successful render into a failed job.
            log.debug("Unavailable MCP report for node %s", node_id, exc_info=True)

    def _video(self, node_id, info, path, params):
        root = self.outputs.resolve()
        relative = _output(root, path)
        if not relative:
            return
        video = {"node_id": node_id, "file": relative, "interrupted": info.get("interrupted") is True}
        video["options"], video["warnings"] = _final_options(root, info, params)
        for key in ("preview_frames", "preview_clips", "clip"):
            if type(info.get(key)) is int:
                video[key] = info[key]
        self.videos.append(video)
        try:
            video.update(_probe(path))
        except Exception:
            log.debug("Unavailable video metadata for node %s", node_id, exc_info=True)

    def add_to(self, status, *, mcp):
        if not mcp:
            # The editor polls its normal run endpoint. Only add the optional
            # non-modal reminder, without changing its export or progress semantics.
            pending = [{"clip": e["awaiting_validation"], "total": e["clip_count"], "next": e["next_clip"]}
                       for e in self.extenders if "awaiting_validation" in e]
            if pending:
                status["clipValidation"] = pending
        elif self.extenders or self.videos:
            status["generation"] = {"extenders": self.extenders, "videos": self.videos}
            files = list(status.get("saved", []))
            for video in self.videos:
                files.append(video["file"])
                project = video["options"]["auto_save_project"]
                if "file" in project:
                    files.append(project["file"])
            status["saved"] = list(dict.fromkeys(files))
