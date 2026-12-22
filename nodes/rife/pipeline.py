"""Frame timing, source routing and bounded working storage for the RIFE node."""
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from fractions import Fraction
import math
from pathlib import Path
from time import perf_counter
from traceback import clear_frames

import numpy as np
from PIL import Image, ImageChops, ImageStat

from app_paths import PROJECT_ROOT
from color_models import display_image
from graph_values import Series, VideoReferenceFile
from model_paths import resolve_model
from sound_values import Audio
from studio_log import log

from .cache import _Frames


@dataclass(eq=False)
class _Input:
    image: Image.Image
    pixels: bytes


def _frame(item, size=None):
    if isinstance(item, _Input):
        return item
    # A connected producer may repaint the same PIL buffer on its next call.
    # Own the image used for cut detection, just like the immutable RGB bytes.
    image = _rgb(item, size).copy()
    return _Input(image, image.tobytes())


@contextmanager
def _source(frames, upload, fps, sound, check):
    if isinstance(frames, (Series, Image.Image)):
        seq = frames if isinstance(frames, Series) else Series(1, lambda i: frames)
        yield seq, seq.length, fps, None
        return
    if isinstance(frames, VideoReferenceFile):
        source = Path(frames.path)
        sound = sound and frames.include_audio
    elif frames is None:
        if not upload:
            raise ValueError("Connect frames or browse for a video in RIFE.")
        from media_files import upload_path
        source = upload_path(upload)
    else:
        raise ValueError("Connect a video or an image sequence to RIFE.")
    from .files import open_clip
    with open_clip(source, sound, check, pack=_Input) as clip:
        yield clip, clip.length, clip.fps, clip.audio


def _plan(length, fps, timing, multiplier, target):
    if not 1 <= length <= 10_000:
        raise ValueError("RIFE requires 1 to 10,000 input frames.")
    if not math.isfinite(fps) or not 1 <= fps <= 120:
        raise ValueError("Source FPS must be between 1 and 120.")
    src = Fraction(str(fps)).limit_denominator(1_000_000)
    if timing == "multiply":
        if type(multiplier) is not int or not 2 <= multiplier <= 8:
            raise ValueError("Choose a multiplier from 2 to 8.")
        dst = src * multiplier
    elif timing == "target" and math.isfinite(target):
        dst = Fraction(str(target)).limit_denominator(1_000_000)
    else:
        raise ValueError("Invalid RIFE timing settings.")
    if dst < src or dst > 120:
        raise ValueError(f"Output must be between {fps:g} and 120 FPS. Adjust the multiplier or target FPS.")
    step = src / dst
    # Uniform samples cover the entire original duration, including the last exposure.
    count = int(length / step + Fraction(1, 2))
    if count > 10_000:
        raise ValueError(f"RIFE would produce {count:,} frames. Build Video accepts at most 10,000.")
    return step, count, float(dst)


def _rgb(value, size=None):
    if not isinstance(value, Image.Image):
        raise ValueError("Every frame must be an image.")
    w, h = value.size
    if min(w, h) < 2 or w * h > 24_000_000:
        raise ValueError("RIFE requires at least 2 × 2 pixels and at most 24 megapixels per frame.")
    if size and value.size != size:
        raise ValueError("All input frames must have the same dimensions.")
    image = display_image(value)
    if image.mode == "RGB" and not image.has_transparency_data:
        return image
    if image.mode.startswith("I;16"):
        # A connected image can bypass the host's 16-bit file conversion.
        # Round the full unsigned range to 8 bits, matching the native loader.
        samples = np.asarray(image)
        gray = ((samples.astype(np.uint32) + 128) // 257).astype(np.uint8)
        if image.has_transparency_data:
            gray[samples == image.info["transparency"]] = 0
        return Image.fromarray(gray).convert("RGB")
    if image.has_transparency_data or "A" in image.getbands():
        rgba = image.convert("RGBA")
        return Image.composite(rgba.convert("RGB"), Image.new("RGB", size or image.size), rgba.getchannel("A"))
    return image.convert("RGB")


def _transition(a, b, threshold):
    if a.pixels == b.pixels:
        return "still"
    if threshold:
        diff = ImageChops.difference(a.image, b.image)
        means = ImageStat.Stat(diff.resize((48, 32), Image.Resampling.BOX)).mean
        if sum(means) / (3 * 255) >= threshold / 100:
            return "cut"
    return "motion"


def _release_cuda():
    """Release unused PyTorch blocks once, after inference and before downstream nodes."""
    import torch
    if not torch.cuda.is_initialized():
        return
    try:
        # A cancelled batch may still have non-blocking copies in this stream.
        torch.cuda.current_stream().synchronize()
    except RuntimeError as exc:
        log.warning("RIFE · CUDA stream cleanup failed · %s", exc)
    try:
        before = torch.cuda.memory_reserved()
        torch.cuda.empty_cache()
        log.info("RIFE · PyTorch CUDA reserved %.0f → %.0f MiB · allocated %.0f MiB",
                 before / 2**20, torch.cuda.memory_reserved() / 2**20,
                 torch.cuda.memory_allocated() / 2**20)
    except RuntimeError as exc:
        log.warning("RIFE · CUDA cache cleanup failed · %s", exc)
    release_host = getattr(getattr(torch, "accelerator", None), "empty_host_cache", None)
    if release_host is not None:
        try:
            release_host()
        except RuntimeError as exc:
            log.warning("RIFE · Pinned memory cleanup failed · %s", exc)


def _engine(path, device, resolution, size, resources):
    import torch
    from .engine import Engine
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Select Auto or CPU.")
    file = resolve_model("diffusion_models", path)
    if not file.is_file() or file.suffix.lower() != ".safetensors":
        raise ValueError(f"Download {Path(path).name} from Model Manager → Video → RIFE.")
    if resolution == "auto":
        divisor = 1
        while math.prod(size) > 2_359_296 * divisor**2:
            divisor *= 2
    else:
        divisor = {"full": 1, "half": 2, "quarter": 4}[resolution]
    log.info("RIFE · %s · %s · motion 1/%d", file.name, device, divisor)
    if device == "cuda":
        # Register before allocating weights so a partially loaded model is covered.
        resources.callback(_release_cuda)
    return Engine(file, size, device, divisor)


class _Batches:
    """Preserve the output grid, including originals and holds between GPU predictions."""
    def __init__(self, store, check, count, requested):
        self.store, self.check, self.count = store, check, count
        self.requested = requested
        self.notify = getattr(check, "report", None)
        self.net = self.pending = None
        self.rows = []
        self.last_original = None
        self.limit = 1
        self.queued = self.passes = self.peak = 0

    def start(self, net):
        self.net = net
        self.limit = net.batch_limit(self.requested)
        if net.device == "cuda":
            log.info("RIFE · GPU batch %s · up to %d interpolated frames per pass", self.requested, self.limit)

    def push(self, row):
        # Rows are original bytes, None for a hold, or (left, right, t) for a prediction.
        # A freeze can span several source intervals or batches. Each hold reuses
        # the previous cache offset. Never repeat an intervening prediction here.
        if isinstance(row, tuple):
            self.last_original = None
        elif row is not None:
            if row == self.last_original:
                row = None
            else:
                self.last_original = row
        self.rows.append(row)
        self.queued += isinstance(row, tuple)
        if self.queued >= self.limit or len(self.rows) >= 2 * self.limit or self.net is None:
            self.flush()

    def _write(self):
        if self.pending is None:
            return
        rows, download = self.pending
        self.pending = None
        results = iter(download.wait()) if download is not None else None
        for row in rows:
            self.check()
            self.store.put(next(results) if isinstance(row, tuple) else row)
        if self.notify:
            self.notify(len(self.store.offsets) / self.count)

    def _send(self, rows):
        jobs = [row for row in rows if isinstance(row, tuple)]
        download = None
        if jobs:
            self.check()
            if len(jobs) <= self.limit:
                download = self.net.submit(jobs, self.check)
                if download is None:
                    self.limit = max(1, len(jobs) // 2)
                    log.warning("RIFE · reducing GPU batch to %d after CUDA ran out of memory", self.limit)
            if download is None:
                # The failed batch hasn't reached the cache. Split only the uncommitted rows.
                split = len(rows) // 2
                self._send(rows[:split])
                self._send(rows[split:])
                return
            self.peak = max(self.peak, len(jobs))
            self.passes += 1
        # The next CUDA pass is already running while the previous batch is cached.
        self._write()
        self.pending = rows, download
        if not jobs or self.net.device == "cpu":
            self._write()

    def flush(self):
        if self.rows:
            self._send(self.rows)
            self.rows = []
            self.queued = 0

    def finish(self):
        self.flush()
        self._write()


def _generate(seq, n, store, prev, count, step, path, device, resolution, cut, check, batch, resources):
    # j * step is the exact fractional source index of output j, even at 23.976 FPS.
    advance, unit = step.numerator, step.denominator
    j, cuts, inferred, pairs = 0, 0, 0, 0
    queue = _Batches(store, check, count, batch)
    started = perf_counter()
    for i, item in enumerate(seq, 1):
        check()
        if i >= n:
            raise ValueError("RIFE input has more frames than declared.")
        curr = _frame(item, store.size)
        pairs = i
        boundary = i * unit
        kind = None
        # Reserve the last sample for the final original, even after rounding short clips.
        while j < count - 1 and j * advance < boundary:
            check()
            phase = j * advance - (boundary - unit)
            if phase == 0:
                queue.push(prev.pixels)
            else:
                if kind is None:
                    kind = _transition(prev, curr, cut)
                    cuts += int(kind == "cut")
                if kind == "cut" and count - j <= n - i:
                    # A hold here would leave too few samples for the remaining
                    # originals. Start this shot now so a one-frame cut survives.
                    queue.push(curr.pixels)
                elif kind != "motion":
                    queue.push(prev.pixels)
                else:
                    if queue.net is None:
                        queue.start(_engine(path, device, resolution, store.size, resources))
                    queue.push((prev.pixels, curr.pixels, phase / unit))
                    inferred += 1
            j += 1
        if kind != "still":
            prev = curr
    if pairs + 1 != n:
        raise ValueError("RIFE input ended before the declared frame count.")
    queue.push(prev.pixels)
    for _ in range(j + 1, count):
        check()
        queue.push(None)
    queue.finish()
    if len(store.offsets) != count:
        raise ValueError("Unexpected RIFE output length.")
    check()
    elapsed = max(perf_counter() - started, 1e-6)
    log.info("RIFE · %d → %d frames · %d interpolated · passes %d · max batch %d · %d cuts · "
             "%.2f s · %.2f output frames/s · cache %.0f MiB RAM + %.0f MiB disk",
             n, count, inferred, queue.passes, queue.peak, cuts, elapsed, count / elapsed,
             store.ram_bytes / 2**20, store.disk_bytes / 2**20)


def interpolate(frames, audio, upload, fps, path, device, timing, multiplier,
                target, resolution, cut, keep_audio, batch="auto", *, check):
    check()
    if batch not in ("auto", "1", "2", "4", "8", "16"):
        raise ValueError("Select Auto or a GPU batch of 1, 2, 4, 8 or 16.")
    if keep_audio and audio is not None and not isinstance(audio, Audio):
        raise ValueError("Connect one audio track.")
    store = None
    try:
        with _source(frames, upload, fps, keep_audio and audio is None, check) as source:
            data, n, rate, track = source
            step, count, output_rate = _plan(n, rate, timing, multiplier, target)
            iterator = iter(data)
            first = _frame(next(iterator, None))
            store = _Frames(first.image.size)
            log.info("RIFE · %d × %d · %g → %g FPS · %d frames", *first.image.size, rate, output_rate, count)
            # The network and pending transfers belong to _generate's local scope.
            # Drop those references before the registered allocator cleanup runs.
            with ExitStack() as resources:
                try:
                    _generate(iterator, n, store, first, count, step, path, device, resolution,
                              cut, check, batch, resources)
                except BaseException as exc:
                    # Preserve the traceback, without retaining its intermediate tensors.
                    clear_frames(exc.__traceback__)
                    raise
        sound = audio if audio is not None else track
        return Series(count, store.get), sound if keep_audio else None, output_rate, count
    except BaseException:
        if store is not None:
            store.close()
        raise
