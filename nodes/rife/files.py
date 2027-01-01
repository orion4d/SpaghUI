"""Frame-accurate local file input for RIFE. No SpaghUI export code is modified."""

from concurrent.futures import ThreadPoolExecutor, TimeoutError as ReadTimeout
from contextlib import closing, contextmanager
from dataclasses import dataclass
from fractions import Fraction
import json
import math
import shutil
import subprocess
from tempfile import TemporaryFile
from time import monotonic

import numpy as np
from PIL import Image

from sound_values import Audio, MAX_SAMPLES, check_format


@dataclass
class _Clip:
    fps: float
    length: int
    size: tuple[int, int]
    audio: Audio | None
    _frames: object

    def __iter__(self):
        return iter(self._frames)


@contextmanager
def _pipe(command, check):
    """Poll a blocking stdout read on both Windows and Unix. Kill before joining."""
    check()
    with TemporaryFile() as errors, ThreadPoolExecutor(max_workers=1) as reader:
        with subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=errors, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc:
            ahead = None

            def read(n=-1, *, prefetch=False):
                nonlocal ahead
                check()
                if ahead is None:
                    pending = reader.submit(proc.stdout.read, n)
                else:
                    expected, pending = ahead
                    ahead = None
                    if expected != n:
                        raise ValueError("Unexpected video frame size.")
                deadline = monotonic() + 300
                while True:
                    try:
                        data = pending.result(timeout=.15)
                        if prefetch and len(data) == n:
                            ahead = n, reader.submit(proc.stdout.read, n)
                        return data
                    except ReadTimeout:
                        check()
                        if monotonic() >= deadline:
                            raise ValueError("Video decoding timed out. Check the source file.")

            try:
                yield read
                while proc.poll() is None:
                    check()
                    try:
                        proc.wait(timeout=.15)
                    except subprocess.TimeoutExpired:
                        continue
                # A truncated Matroska stream can produce a zero exit status.
                length = errors.seek(0, 2)
                if proc.returncode or length:
                    errors.seek(max(0, length - 1024))
                    detail = errors.read().decode("utf-8", "replace").strip()
                    raise ValueError(f"Cannot decode video. Check for an incomplete file. {detail}")
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()


def _probe(probe, source, check, entries, *args):
    with _pipe([probe, "-v", "error", *args, "-show_entries", entries, "-of", "json", *source], check) as read:
        result = read()
    return json.loads(result)


def _rate(value):
    try:
        return float(Fraction(value))
    except (ValueError, ZeroDivisionError, TypeError):
        return 0.


def _validate_size(width, height):
    if min(width, height) < 2 or width * height > 24_000_000:
        raise ValueError("RIFE requires at least 2 × 2 pixels and at most 24 megapixels per frame.")


def _display_size(video):
    """Convert coded width to square pixels before accounting for autorotation."""
    width, height = video["width"], video["height"]
    _validate_size(width, height)
    sar = _rate(video.get("sample_aspect_ratio", "").replace(":", "/"))
    if sar > 0:
        width = round(width * sar)
        _validate_size(width, height)
    rotation = next((s["rotation"] for s in video.get("side_data_list", []) if "rotation" in s), 0)
    if rotation % 90:
        raise ValueError("Convert the source rotation to a multiple of 90 degrees first.")
    return (height, width) if rotation % 180 else (width, height)


def _timing(probe, source, video, check):
    """Validate presentation times, including B frames and millisecond MKV clocks."""
    width, height = video["width"], video["height"]
    _validate_size(width, height)
    declared = int(video.get("nb_frames", 0))
    # A stream-copy cut can retain reference packets marked for discard. Count
    # presented frames for timing and only discount explicitly hidden packets.
    limit = min(20_000, max(10_001, declared))
    records = _probe(probe, source, check, "frame=best_effort_timestamp_time,duration,duration_time,width,height:packet=flags",
                     "-select_streams", str(video["index"]), "-read_intervals", f"%+#{limit}",
                     "-threads", "4").get("packets_and_frames", [])
    frames = [r for r in records if r["type"] == "frame"]
    discarded = sum("D" in r.get("flags", "") for r in records if r["type"] == "packet")
    n = len(frames)
    if n > 10_000 or declared - discarded > 10_000:
        raise ValueError("RIFE video input exceeds 10,000 frames. Choose a shorter clip.")
    if not n or n + discarded < declared:
        raise ValueError("Incomplete video or missing frames. Choose a complete clip.")
    if any((frame["width"], frame["height"]) != (width, height) for frame in frames):
        raise ValueError("RIFE requires the same dimensions for every frame.")
    try:
        t = [float(frame["best_effort_timestamp_time"]) for frame in frames]
    except (KeyError, ValueError) as exc:
        raise ValueError("Missing video timestamps. Convert to constant frame rate first.") from exc
    if not all(map(math.isfinite, t)) or any(b <= a for a, b in zip(t, t[1:])):
        raise ValueError("Invalid video timestamps. Convert to constant frame rate first.")
    tick = _rate(video.get("time_base"))
    epsilon = min(.002, tick) + .000003
    last = float(frames[-1].get("duration_time", 0)) or None
    rates = ("avg_frame_rate", "r_frame_rate")
    # FFprobe can report one tick for every H.264 frame on a 1/600 MP4 clock.
    # Only replace that uniform placeholder when the video track has a known end.
    # A single short final frame must still fail, as must irregular PTS below.
    if (n > 1 and tick > 0 and t[1] - t[0] > tick + epsilon
            and "start_pts" in video and "duration_ts" in video
            and all(frame.get("duration") == 1 for frame in frames)):
        last = (video["start_pts"] + video["duration_ts"]) * tick - t[-1]
        # A rounded track length can skew the average on a coarse clock.
        rates = ("r_frame_rate", "avg_frame_rate")
    for key in rates:
        fps = _rate(video.get(key))
        if not 1 <= fps <= 120:
            continue
        if last is not None and abs(last - 1 / fps) > epsilon:
            continue
        if all(abs(timestamp - t[0] - i / fps) <= epsilon for i, timestamp in enumerate(t)):
            return t[0], fps, n
    raise ValueError("RIFE needs constant frame rate video at 1–120 FPS. Convert the source to CFR first.")


def _audio(command, stream, start, duration, check):
    """Align the first audio track to video time zero, trim the end and pad gaps."""
    channels, rate = stream["channels"], int(stream["sample_rate"])
    check_format(rate, channels)
    samples = round(duration * rate)
    if samples * channels > MAX_SAMPLES:
        raise ValueError(f"Clip audio exceeds the {MAX_SAMPLES:,} sample limit. Disable audio or shorten the video.")
    # Preserve short timestamp gaps without triggering on millisecond clock rounding.
    filters = (f"asetpts=PTS-({start:.9f})/TB,aresample={rate}:async=1:first_pts=0:min_hard_comp=0.005,"
               f"apad,atrim=end_sample={samples}")
    args = [*command, "-map", f"0:{stream['index']}", "-af", filters, "-ar", str(rate),
            "-ac", str(channels), "-f", "f32le", "pipe:1"]
    with _pipe(args, check) as read:
        raw = read()
    if len(raw) != samples * channels * 4:
        raise ValueError("Incomplete audio track. Disable audio or choose another file.")
    return Audio(np.frombuffer(raw, dtype="<f4").reshape(samples, channels).T, rate)


def _decode(command, video, size, count, check, pack=None):
    # Build Video takes RGB. Composite transparent source pixels on black here.
    alpha = video.get("pix_fmt", "").startswith(("rgba", "bgra", "argb", "abgr", "yuva", "gbrap", "ya", "pal8"))
    # The native VP8/9 decoders discard the auxiliary alpha track.
    tags = {key.lower(): value for key, value in video.get("tags", {}).items()}
    if tags.get("alpha_mode") == "1" and video.get("codec_name") in ("vp8", "vp9"):
        decoder = "libvpx" if video["codec_name"] == "vp8" else "libvpx-vp9"
        command = [*command[:-2], "-c:v", decoder, *command[-2:]]
        alpha = True
    mode = "RGBA" if alpha else "RGB"
    nbytes = math.prod(size) * len(mode)
    filters = []
    if math.prod(size) != video["width"] * video["height"]:
        filters = ["-vf", f"scale={size[0]}:{size[1]}:flags=lanczos,setsar=1"]
    args = [*command, "-map", f"0:{video['index']}", *filters, "-fps_mode", "passthrough",
            "-pix_fmt", "rgba" if alpha else "rgb24", "-f", "rawvideo", "pipe:1"]
    with _pipe(args, check) as read:
        for index in range(count):
            data = read(nbytes, prefetch=index + 1 < count)
            if len(data) != nbytes:
                raise ValueError(f"Video ended at frame {index} of {count}. Check the source file.")
            image = Image.frombytes(mode, size, data)
            if alpha:
                image = Image.composite(image.convert("RGB"), Image.new("RGB", size), image.getchannel("A"))
            if pack:
                # The network and cache can reuse RGB bytes directly. Keep Pillow for cut detection.
                image = pack(image, image.tobytes() if alpha else data)
            if index + 1 < count:
                yield image
        if read(1):
            raise ValueError("Video length changed during processing. Check the source file.")
    # Validate decoder exit even if the caller consumes exactly the advertised count.
    yield image


@contextmanager
def open_clip(path, keep_audio, checkpoint, *, pack=None):
    """Open one local clip. The RGB iterator is single-use and lives inside the context."""
    if path.suffix.lower() not in {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"} or not path.is_file():
        raise ValueError("Choose an existing MP4, MOV, MKV, WebM, AVI or M4V video.")
    ffmpeg, probe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if not ffmpeg or not probe:
        raise ValueError("RIFE file input requires FFmpeg and ffprobe on PATH.")
    source = ["-protocol_whitelist", "file", "-format_whitelist", "mov,matroska,avi,m4v",
              "-i", str(path.resolve())]
    entries = ("stream=index,codec_type,codec_name,width,height,pix_fmt,sample_aspect_ratio,nb_frames,r_frame_rate,avg_frame_rate,"
               "time_base,start_pts,duration_ts,channels,sample_rate:stream_disposition=attached_pic:"
               "stream_side_data=rotation:stream_tags=alpha_mode")
    streams = _probe(probe, source, checkpoint, entries).get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"
                  and not s.get("disposition", {}).get("attached_pic")), None)
    if not video:
        raise ValueError("The chosen file has no video track.")
    size = _display_size(video)
    start, fps, count = _timing(probe, source, video, checkpoint)
    command = [ffmpeg, "-nostdin", "-v", "error", "-xerror", "-copyts", "-threads", "4", *source]
    stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    audio = _audio(command, stream, start, count / fps, checkpoint) if keep_audio and stream else None
    with closing(_decode(command, video, size, count, checkpoint, pack)) as frames:
        yield _Clip(fps, count, size, audio, frames)
