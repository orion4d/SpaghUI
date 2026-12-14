"""Finite RGB sequences, with bounded RAM and an automatically closed scratch file."""

import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from app_paths import PROJECT_ROOT
from graph_values import Series
from PIL import Image

from ..minimax_h3.reference_input import VideoReferenceFile


class FrameStore:
    def __init__(self):
        folder = PROJECT_ROOT / "tmp"
        folder.mkdir(exist_ok=True)
        self.file = tempfile.SpooledTemporaryFile(max_size=64 * 1024**2, dir=folder)
        self.count = 0
        self.fps = 24.0
        self.audio = None

    def append(self, rgb):
        h, w, c = rgb.shape
        if c != 3 or rgb.dtype != np.uint8:
            raise ValueError("Expected RGB8 pixels.")
        if self.count and (w, h) != (self.width, self.height):
            raise ValueError("Every RelayVSR frame must be the same size.")
        self.width, self.height = w, h
        self.file.write(np.ascontiguousarray(rgb).tobytes())
        self.count += 1

    def image(self, i):
        if not 0 <= i < self.count:
            raise IndexError(i)
        size = self.width * self.height * 3
        self.file.seek(i * size)
        return Image.frombytes("RGB", (self.width, self.height), self.file.read(size))

    def close(self):
        self.file.close()


def soundtrack(path, check):
    from sound_values import MAX_SAMPLES, load_audio

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise ValueError("FFmpeg is required for video audio.")
    with tempfile.TemporaryDirectory(prefix="relay-audio-") as temp, tempfile.TemporaryFile() as err:
        target = Path(temp) / "track.wav"
        cmd = [
            ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-vn",
            "-c:a",
            "pcm_f32le",
            "-fs",
            str(MAX_SAMPLES * 4 + 65536),
            str(target),
        ]
        with subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=err,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ) as proc:
            try:
                while proc.poll() is None:
                    check()
                    try:
                        proc.wait(timeout=0.2)
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                if proc.poll() is None:
                    proc.kill()
        if proc.returncode:
            err.seek(0)
            msg = err.read().decode(errors="replace")
            if "matches no streams" in msg or "does not contain any stream" in msg:
                return None
            raise ValueError(
                "RelayVSR could not read audio. Disable Include audio or check the source. " + msg[-400:]
            )
        return load_audio(target)


def read_source(images, check):
    store = FrameStore()
    try:
        if isinstance(images, VideoReferenceFile):
            import cv2

            reader = cv2.VideoCapture(str(images.path), cv2.CAP_FFMPEG)
            try:
                if not reader.isOpened():
                    raise ValueError("Unable to open the source video.")
                rate = reader.get(cv2.CAP_PROP_FPS)
                if not math.isfinite(rate) or not 1 <= rate <= 120:
                    raise ValueError("Build Video expects a video at 1 to 120 FPS.")
                store.fps = rate
                expected = reader.get(cv2.CAP_PROP_FRAME_COUNT)
                while True:
                    check()
                    ok, bgr = reader.read()
                    if not ok:
                        break
                    if store.count >= 10000:
                        raise ValueError("Build Video supports up to 10000 frames.")
                    store.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            finally:
                reader.release()
            if math.isfinite(expected) and expected > 0 and round(expected) != store.count:
                from studio_log import log

                log.warning("RelayVSR · read %d frames, container reported %d", store.count, round(expected))
            if images.include_audio:
                store.audio = soundtrack(images.path, check)
        else:
            for im in images if isinstance(images, Series) else (images,):
                check()
                if not isinstance(im, Image.Image):
                    raise ValueError("Connect a video or RGB image sequence.")
                store.append(np.asarray(im.convert("RGB")))
        if not store.count:
            raise ValueError("No frames in RelayVSR source.")
        return store
    except BaseException:
        store.close()
        raise
