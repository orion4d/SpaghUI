"""One-pass video input, clip-wide depth normalization and lazy SpaghUI frame outputs."""

from contextlib import contextmanager, closing
import math
from pathlib import Path
import shutil
from tempfile import SpooledTemporaryFile, TemporaryDirectory
from weakref import finalize

import numpy as np
from PIL import Image

from app_paths import PROJECT_ROOT
from color_models import display_image
from graph_values import Series, VideoReferenceFile
from studio_log import log

from .maps import compute_device, depth_map, mask_lut
from .video_weights import resolve


def _path(upload, name):
    from media_files import upload_path

    if upload:
        path = upload_path(upload)
    elif name:
        root = (PROJECT_ROOT / "data" / "inputs" / "DepthAnything").resolve()
        if any(c in name for c in ("/", "\\", ":", "\0")):
            raise ValueError("Enter a filename from data/inputs/DepthAnything without a path.")
        path = (root / name).resolve()
        if path.parent != root or not path.is_file():
            raise ValueError(f"Missing video in data/inputs/DepthAnything: {name}")
    else:
        raise ValueError("Choose a video or connect a sequence of frames.")
    if path.suffix.lower() not in {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}:
        raise ValueError("Choose an MP4, MOV, MKV, WebM, AVI or M4V video.")
    return path


def _check_matroska(path, check):
    """FFmpeg may report normal EOF even when the declared Segment extends past EOF."""
    with path.open("rb") as stream:
        if stream.read(4) != b"\x1a\x45\xdf\xa3":
            return  # Let the decoder identify other formats with this extension.
        end = stream.seek(0, 2)
        stream.seek(0)
        while stream.tell() < end:
            check()
            # EBML element IDs keep their length bit, sizes omit it.
            lead = stream.read(1)
            if not lead or lead[0] < 0x10:
                return
            element = lead + stream.read(8 - lead[0].bit_length())
            first = stream.read(1)
            if not first or not first[0]:
                raise ValueError(f"Incomplete Matroska header in {path.name}.")
            length = 9 - first[0].bit_length()
            encoded = first + stream.read(length - 1)
            marker = 1 << (7 * length)
            size = int.from_bytes(encoded, "big") - marker
            if len(encoded) != length:
                raise ValueError(f"Incomplete Matroska header in {path.name}.")
            if size == marker - 1:
                # Live files can have an open-ended Segment. Check its children.
                if element == b"\x18\x53\x80\x67":
                    continue
                return
            if stream.tell() + size > end:
                raise ValueError(f"Truncated video {path.name}. Select a complete file.")
            stream.seek(size, 1)


def _check_media_data(path, check):
    """OpenCV treats a truncated packet like EOF. Frame counts can include trimmed frames."""
    if path.suffix.lower() in {".mkv", ".webm"}:
        return _check_matroska(path, check)
    if path.suffix.lower() not in {".mp4", ".mov", ".m4v"}:
        return
    with path.open("rb") as stream:
        end = stream.seek(0, 2)
        offset = 0
        # Skip top-level boxes by their declared sizes, without reading the media payload.
        while offset + 8 <= end:
            check()
            stream.seek(offset)
            header = stream.read(8)
            size = int.from_bytes(header[:4], "big")
            if size == 1:  # Extended 64-bit box size.
                size = int.from_bytes(stream.read(8), "big")
            if size < 8:  # Zero means the box runs to EOF.
                break
            offset += size
            if header[4:] == b"mdat" and offset > end:
                raise ValueError(f"Truncated video {path.name}. Select a complete file.")


def _check_short_read(path, decoded, expected, check):
    """Distinguish a bad packet from edit lists and approximate frame counts."""
    from nodes.build_video import ffmpeg_run

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise ValueError(f"Decoded only {decoded} of {expected} frames. FFmpeg is required to verify this file.")
    with TemporaryDirectory(prefix="spagh-depth-") as folder:
        progress = Path(folder) / "decode.txt"
        try:
            ffmpeg_run([ffmpeg, "-nostdin", "-v", "error", "-xerror", "-progress", str(progress),
                        "-i", str(path), "-map", "0:v:0", "-an", "-vsync", "0", "-f", "null", "-"], check)
        except ValueError as exc:
            raise ValueError(f"Video decoding failed after {decoded} frames. Check the source file.") from exc
        counts = [int(line[6:]) for line in progress.read_text().splitlines() if line.startswith("frame=")]
        if not counts or counts[-1] != decoded:
            raise ValueError(f"Incomplete video. Decoded {decoded} of {counts[-1] if counts else expected} frames.")


def _last_duration(path, fallback, check):
    """OpenCV exposes frame starts only. Read packet timing without decoding again."""
    from nodes.build_video import ffmpeg_run

    probe = shutil.which("ffprobe")
    if not probe:
        return fallback
    with TemporaryDirectory(prefix="spagh-depth-") as folder:
        timing = Path(folder) / "packets.csv"
        try:
            ffmpeg_run([probe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "packet=pts_time,duration_time", "-of", "csv=p=0", "-o", str(timing), str(path)], check)
            # B frames can arrive out of presentation order.
            rows = (line.split(",") for line in timing.read_text().splitlines())
            _, duration = max((float(row[0]), float(row[1])) for row in rows
                              if len(row) >= 2 and "N/A" not in row[:2])
            if math.isfinite(duration) and duration > 0:
                return duration
        except (OSError, ValueError):
            pass
    return fallback


def _timeline(path, timestamps, rate, check):
    """Build Video takes one constant rate. Resample indices, never the model inputs."""
    times = np.asarray(timestamps) - timestamps[0]
    intervals = np.diff(times)
    # Compare against the whole clock. Tiny interval errors can add up to
    # many frames even when every individual step looks like constant FPS.
    if not len(intervals) or not np.isfinite(intervals).all() or np.any(intervals <= 0) or (
            np.abs(times - np.arange(len(times)) / rate).max() <= .0011):
        return range(len(times)), rate

    # Keep even a short fast burst. On millisecond clocks prefer the nominal
    # period when it explains the fastest interval (e.g. 33/34 ms at 30 FPS).
    step = float(intervals.min())
    if abs(1 / rate - step) <= .0011 and np.allclose(times * 1000, np.rint(times * 1000), atol=1e-6, rtol=0):
        step = 1 / rate
    tail = _last_duration(path, step, check)
    duration = times[-1] + tail
    if duration > 10_000:
        raise ValueError("Video is too long for Build Video at 1 FPS.")
    if tail < step - .0011:
        step = tail
    count = min(10_000, max(len(times), round(duration * min(120, 1 / step))))
    rate = float(np.clip(count / duration, 1, 120))
    starts = np.rint(times * rate).astype(np.int64)
    # Give each input at least one slot, reserving room for the last frames
    # even if rounding or the 10,000 frame limit would merge their starts.
    order = np.arange(len(times))
    starts = order + np.clip(np.maximum.accumulate(starts - order), 0, count - len(times))
    indices = np.searchsorted(starts, np.arange(count), side="right") - 1
    log.info("Video Depth Anything · variable frame rate · %d → %d frames · %.3f FPS · %.3f s",
             len(times), count, rate, duration)
    return indices.tolist(), rate


@contextmanager
def _source(images, upload, local, fps, check):
    if isinstance(images, Series):
        yield iter(images), images.length, fps, None
        return
    if isinstance(images, Image.Image):
        yield iter((images,)), 1, fps, None
        return
    import cv2

    file = images.path if isinstance(images, VideoReferenceFile) else _path(upload, local.strip())
    _check_media_data(file, check)
    reader = cv2.VideoCapture(str(file), cv2.CAP_FFMPEG)
    try:
        if not reader.isOpened():
            raise ValueError(f"Cannot open video {file.name}.")
        rate = reader.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(rate) or not 1 <= rate <= 120:
            raise ValueError("Build Video requires a source between 1 and 120 FPS.")
        count = reader.get(cv2.CAP_PROP_FRAME_COUNT)
        expected = round(count) if math.isfinite(count) and count > 0 else None
        timestamps = []

        def frames():
            decoded = 0
            while True:
                check()
                ok, bgr = reader.read()
                if not ok:
                    break
                decoded += 1
                timestamps.append(reader.get(cv2.CAP_PROP_POS_MSEC) / 1000)
                yield Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            if expected and 0 < decoded < expected:
                _check_short_read(file, decoded, expected, check)

        yield frames(), expected, rate, (file, timestamps)
    finally:
        reader.release()


class _Maps:
    """Keep only model-sized depth planes. The temporary file lives with the output series."""

    def __init__(self):
        folder = PROJECT_ROOT / "tmp"
        folder.mkdir(exist_ok=True)
        self.file = SpooledTemporaryFile(max_size=64 * 1024**2, dir=folder)
        finalize(self, self.file.close)
        self.count = 0
        self.lo, self.hi = math.inf, -math.inf

    def append(self, depth):
        lo, hi = float(depth.min()), float(depth.max())
        if not (math.isfinite(lo) and math.isfinite(hi)):
            raise ValueError("Video Depth Anything returned non-finite depth values.")
        self.lo, self.hi = min(lo, self.lo), max(hi, self.hi)
        if self.count and depth.shape != self.shape:
            raise ValueError("Inconsistent Video Depth Anything output dimensions.")
        self.shape = depth.shape
        self.file.write(memoryview(np.ascontiguousarray(depth, dtype=np.float32)).cast("B"))
        self.count += 1

    def grey(self, index, size):
        import torch
        from torch.nn import functional as F

        if not 0 <= index < self.count:
            raise IndexError(index)
        frame = np.empty(self.shape, dtype=np.float32)
        self.file.seek(index * frame.nbytes)
        if self.file.readinto(frame) != frame.nbytes:
            raise ValueError("Incomplete temporary depth frame.")
        depth = torch.from_numpy(frame)
        if frame.shape != size[::-1]:
            depth = F.interpolate(depth[None, None], size=size[::-1], mode="bilinear", align_corners=True)[0, 0]
        depth.sub_(self.lo).mul_(255.0 / max(self.hi - self.lo, 1e-8))
        return Image.fromarray(depth.round_().clamp_(0, 255).byte().numpy())


def estimate(images, upload, local, fps, path, resolution, device, invert_depth,
             minimum, maximum, softness, invert_mask, *, check):
    check()
    lut = mask_lut(minimum, maximum, softness, invert_mask)
    size = None
    seen = 0

    def validated(source):
        nonlocal size, seen
        for frame in source:
            check()
            if not isinstance(frame, Image.Image):
                raise ValueError("Connect an image sequence or a video.")
            if size is None:
                size = frame.size
                if size[0] * size[1] > 24_000_000:
                    raise ValueError("Build Video accepts frames up to 24 megapixels.")
            if frame.size != size:
                raise ValueError("All frames in the sequence must be the same size.")
            if seen >= 10_000:
                raise ValueError("Build Video supports up to 10000 frames.")
            seen += 1
            if expected and hasattr(check, "report") and (seen == 1 or seen % 4 == 0):
                check.report(min(.99, (seen + maps.count) / (2 * expected)))
            yield display_image(frame)

    maps = _Maps()
    try:
        with _source(images, upload, local, fps, check) as (source, expected, rate, timing):
            file = resolve(path, check)
            target = compute_device(device, video=True)
            from .temporal import predict
            log.info("Video Depth Anything · %s · %s frames · %.3g FPS · size %s",
                     target, expected or "unknown", rate, resolution)
            with closing(predict(validated(source), file, int(resolution), target, check)) as results:
                for depth in results:
                    maps.append(depth)
                    if maps.count == 1 or maps.count % 22 == 0:
                        log.info("Video Depth Anything · %d/%s frames", maps.count, expected or "?")
                    if expected and hasattr(check, "report") and maps.count % 4 == 0:
                        check.report(min(.99, (seen + maps.count) / (2 * expected)))
        if not seen or seen != maps.count:
            raise ValueError(f"Video Depth Anything received {seen} frames and returned {maps.count}.")
        if expected and seen != expected:
            log.warning("Video Depth Anything · decoded %d frames, container reported %d", seen, expected)
        indices = range(seen)
        if timing:
            indices, rate = _timeline(*timing, rate, check)
        check()
        if hasattr(check, "report"):
            check.report(1.0)
    except BaseException:
        maps.file.close()
        raise

    count = len(indices)
    log.info("Video Depth Anything · %d frames · %d × %d", count, *size)
    depth_frames = Series(count, lambda i: depth_map(maps.grey(indices[i], size), invert_depth))
    masks = Series(count, lambda i: maps.grey(indices[i], size).point(lut))
    return depth_frames, masks, rate, count
