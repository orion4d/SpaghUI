"""One forward pass. Keep the tracker state bounded and expose replayable graph series."""

from contextlib import contextmanager
import io
import math
import subprocess
from tempfile import SpooledTemporaryFile
from threading import Lock
from weakref import finalize

from PIL import Image, ImageChops

from app_paths import PROJECT_ROOT
from color_models import display_image
from graph_values import Series, VideoReferenceFile
from nodes.segmentation_common import mask_channel, model_rgb
from studio_log import log

from .images import select
from .runtime import combine, cutout, network, overlay, refine, resolve


_MAX_FRAMES = 10_000
_POINTER_WINDOW = 16


def _video_path(value, mode, upload, name):
    from media_files import upload_path

    if isinstance(value, VideoReferenceFile):
        file = value.path
    elif mode == "auto" and upload:
        file = upload_path(upload)
    else:
        name = name.strip()
        if not name or any(c in name for c in "/\\:\0"):
            raise ValueError("Browse for a video, connect frames or enter a filename from data/inputs/SAM31.")
        root = (PROJECT_ROOT / "data" / "inputs" / "SAM31").resolve()
        file = (root / name).resolve()
        if file.parent != root or not file.is_file():
            raise ValueError(f"Missing video in data/inputs/SAM31: {name}")
    if file.suffix.lower() not in {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}:
        raise ValueError("Choose an MP4, MOV, MKV, WebM, AVI or M4V video.")
    return file


def _declared_frame_count(file):
    """Check explicit stream metadata only when the OpenCV estimate looks too high."""
    try:
        value = subprocess.check_output(
            ["ffprobe", "-v", "error", "-protocol_whitelist", "file", "-select_streams", "v:0",
             "-show_entries", "stream=nb_frames", "-of", "csv=p=0", str(file)],
            stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return int(value)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


@contextmanager
def _frames(value, mode, upload, name, fps, check):
    """Yield the source, progress estimate, FPS and actual bounded tracking length."""
    if isinstance(value, Series):
        yield iter(value), value.length, fps, min(value.length, _POINTER_WINDOW)
        return
    if isinstance(value, Image.Image):
        yield iter([value]), 1, fps, 1
        return
    import cv2

    file = _video_path(value, mode, upload, name)
    capture = cv2.VideoCapture(str(file), cv2.CAP_FFMPEG)
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open {file.name}.")
        rate = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(rate) or not 1 <= rate <= 120:
            raise ValueError("The source video must use 1 to 120 FPS.")
        count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        estimate = round(count) if math.isfinite(count) and count >= 1 else None
        width, height = (capture.get(p) for p in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        if width * height > 24_000_000:
            raise ValueError("Video frames cannot exceed 24 megapixels.")

        # Container durations can include audio padding. Track uses the true
        # clip length up to 16 for temporal positions, even on the second frame.
        # Decode that prefix without retaining frames. Reopening also avoids
        # inaccurate frame-zero seeks on videos with long GOPs or delayed starts.
        window = 0
        while window < _POINTER_WINDOW:
            check()
            if not capture.grab():
                break
            window += 1
        if not window:
            raise ValueError("The video contains no readable frames.")
        expected = window if window < _POINTER_WINDOW else estimate
        if expected and expected < window:
            expected = None
        capture.release()
        check()
        capture = cv2.VideoCapture(str(file), cv2.CAP_FFMPEG)
        if not capture.isOpened():
            raise ValueError(f"Could not reopen {file.name}.")

        def read():
            decoded = 0
            while True:
                ok, bgr = capture.read()
                if not ok:
                    break
                decoded += 1
                yield Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            # OpenCV may estimate from container duration, including audio padding.
            if decoded < window:
                raise ValueError("Video ended during the previously decoded prefix. Check the source file.")
            if estimate and decoded < estimate:
                declared = _declared_frame_count(file)
                if declared and decoded < declared:
                    raise ValueError(f"Video ended early ({decoded}/{declared} frames). Check the source file.")

        yield read(), expected, rate, window
    finally:
        capture.release()


class _Frames:
    """Store RGB and the selection once, plus source alpha only when needed."""

    def __init__(self):
        folder = PROJECT_ROOT / "tmp"
        folder.mkdir(exist_ok=True)
        self.stream = SpooledTemporaryFile(max_size=32 * 1024**2, dir=folder)
        self.close = finalize(self, self.stream.close)
        self.index = []
        self.lock = Lock()

    def append(self, rgba, source_alpha=None):
        # RGB outside the selection is needed for the unselected part of Preview.
        start = self.stream.tell()
        rgba.save(self.stream, format="PNG", compress_level=1)
        end = self.stream.tell()
        if source_alpha is not None and source_alpha.getextrema()[0] < 255:
            source_alpha.save(self.stream, format="PNG", compress_level=1)
        self.index.append((start, end - start, self.stream.tell() - end))

    def get(self, i, kind):
        if not 0 <= i < len(self.index):
            raise IndexError(i)
        start, length, alpha_length = self.index[i]
        with self.lock:
            self.stream.seek(start)
            data = self.stream.read(length)
            alpha_data = self.stream.read(alpha_length)
        alpha = None
        if alpha_data:
            with Image.open(io.BytesIO(alpha_data), formats=["PNG"]) as channel:
                alpha = channel.copy()
        with Image.open(io.BytesIO(data), formats=["PNG"]) as frame:
            mask = frame.getchannel("A")
            if kind == "preview":
                # Tint the unassociated RGB before compositing once over black.
                preview = overlay(frame, mask)
                if alpha is not None:
                    preview = Image.composite(preview, Image.new("RGB", frame.size), alpha)
                return preview
            if alpha is not None:
                mask = ImageChops.multiply(mask, alpha)
            if kind == "mask":
                return mask
            result = cutout(frame, mask)
            result.paste((0, 0, 0, 0), mask=mask.point(lambda x: 0 if x else 255))
            return result

    def series(self, kind):
        return Series(len(self.index), lambda i: self.get(i, kind))


def _seed(image, mask, file, device, concept, check):
    if isinstance(mask, Series):
        if mask.length < 1:
            raise ValueError("The initial mask sequence is empty.")
        mask = mask.item(0)
    if mask is not None:
        if not isinstance(mask, Image.Image) or mask.size != image.size:
            raise ValueError("First frame mask must match the video frame size.")
        mask = mask_channel(mask).point(lambda x: 255 if x >= 128 else 0)
        if not mask.getbbox():
            raise ValueError("The first frame mask is empty. White selects the subject.")
        return [mask]
    found, _ = select(image, file, device, *concept, check)
    masks = [part for _, part in found if part.getbbox()]
    if not masks:
        raise ValueError("No matching object in frame 1. Change the prompt or lower Confidence.")
    if len(masks) > 16:
        raise ValueError(f"Found {len(masks)} matches. Select one object or raise Confidence to keep at most 16.")
    return masks


def track(images, mask, mode, upload, name, fps, path, device, prompt, threshold, order, index,
          expand, feather, invert, *, check):
    import torch

    check()
    if isinstance(images, Series) and images.length > _MAX_FRAMES:
        raise ValueError("Build Video accepts at most 10,000 frames.")
    file, device = resolve(path, device)
    store = _Frames()
    try:
        with _frames(images, mode, upload, name, fps, check) as (source, expected, rate, window):
            size = None
            for i, original in enumerate(source):
                check()
                if i >= _MAX_FRAMES:
                    raise ValueError("Build Video accepts at most 10,000 frames.")
                if not isinstance(original, Image.Image):
                    raise ValueError("Connect an image sequence or a video.")
                if original.width * original.height > 24_000_000:
                    raise ValueError("Video frames cannot exceed 24 megapixels.")
                if size and size != original.size:
                    raise ValueError("All video frames must have the same size.")
                frame = display_image(original)
                if i == 0:
                    size = frame.size
                    concept = (prompt, threshold, order, index)
                    log.info("SAM 3.1 Video · %s · %d × %d · %.3g FPS · initializing", device, *size, rate)
                    with torch.inference_mode():
                        initial = _seed(frame, mask, file, device, concept, check)
                        count = len(initial)
                        result = combine(initial, size)
                    first = frame
                else:
                    # The second decoded frame, not the estimate, starts tracking.
                    if i == 1:
                        from .tracking import make_memory, Track
                        with torch.inference_mode():
                            session = Track(network(file, device, make_memory, check), frame_count=window)
                            session.step(model_rgb(first), size, initial)
                        del first, initial
                        check()
                    result = session.step(model_rgb(frame), size)
                check()
                # Apply source alpha when reading each output. Applying it here
                # would lose the distinction between unselected and invisible.
                alpha = frame.getchannel("A") if "A" in frame.getbands() else None
                rgb = frame.convert("RGB") if alpha is not None else frame
                matte = refine(rgb, result, expand, feather, invert)
                store.append(cutout(rgb, matte), alpha)
                if expected and hasattr(check, "report"):
                    check.report(min(.99, (i + 1) / expected))
                if i == 0 or (i + 1) % 12 == 0:
                    log.info("SAM 3.1 Video · %d/%s frames · %d object(s)", i + 1, expected or "?", count)
            if size is None:
                raise ValueError("The video contains no readable frames.")
        check()
        if hasattr(check, "report"):
            check.report(1.)
    except BaseException:
        store.close()
        raise
    frames = len(store.index)
    log.info("SAM 3.1 Video · completed · %d frames", frames)
    return store.series("mask"), store.series("cutout"), store.series("preview"), rate, frames, count
