"""Audio values shared by the graph, encoders and preview player."""

import io
import shutil
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from app_paths import PROJECT_ROOT


AUDIO_EXTENSIONS = (".wav", ".wave", ".flac", ".mp3", ".ogg", ".oga", ".opus", ".aac", ".adts",
                    ".aif", ".aiff", ".aifc", ".alac", ".m4a", ".caf", ".mp4")
MAX_SAMPLES = 32_000_000
MAX_PLAYBACK_BYTES = 512 * 1024 * 1024
TMP = PROJECT_ROOT / "tmp"


def check_format(rate, channels):
    if not 1000 <= rate <= 192000 or not 1 <= channels <= 8:
        raise ValueError("Audio needs 1 to 8 channels and a sample rate from 1 to 192 kHz.")


@dataclass(frozen=True)
class Audio:
    samples: np.ndarray
    rate: int

    def __post_init__(self):
        if self.samples.ndim != 2 or not self.samples.shape[1]:
            raise ValueError("The audio stream is empty or invalid.")
        check_format(self.rate, self.samples.shape[0])
        if self.samples.size > MAX_SAMPLES:
            raise ValueError("The audio exceeds the graph's decoded sample budget (32 million samples).")
        if not np.isfinite(self.samples).all():
            raise ValueError("The audio stream contains invalid samples.")

    def wav(self):
        import soundfile as sf

        output = io.BytesIO()
        sf.write(output, self.samples.T, self.rate, format="WAV", subtype="PCM_16")
        return output.getvalue()


def ffmpeg_to_wav(source, target, codec, byte_limit):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise ValueError("This audio format requires FFmpeg on PATH (for example AAC or ALAC).")
    try:
        result = subprocess.run(
            [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-protocol_whitelist", "file",
             "-format_whitelist", "aac,aiff,caf,flac,mp3,mov,ogg,wav,w64",
             "-i", str(source), "-map", "0:a:0", "-c:a", codec, "-fs", str(byte_limit),
             "-f", "wav", "-y", str(target)],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=180,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError("Audio decoding timed out.") from exc
    if result.returncode:
        message = result.stderr.decode("utf-8", errors="replace").strip().splitlines()
        detail = " " + message[-1] if message else ""
        raise ValueError(f"Could not decode this audio file.{detail}")
    if target.stat().st_size >= byte_limit:
        raise ValueError("The decoded audio exceeds the size limit for this operation.")


@contextmanager
def decoded_audio(source):
    import soundfile as sf

    try:
        original = sf.SoundFile(source)
    except sf.LibsndfileError:
        TMP.mkdir(exist_ok=True)
        with TemporaryDirectory(prefix="audio-decode-", dir=TMP) as directory:
            target = Path(directory) / "decoded.wav"
            if hasattr(source, "read"):
                path = Path(directory) / "source"
                source.seek(0)
                with path.open("wb") as stream:
                    shutil.copyfileobj(source, stream)
            else:
                path = source
            ffmpeg_to_wav(path, target, "pcm_f32le", MAX_SAMPLES * 4 + 4096)
            with sf.SoundFile(target) as decoded:
                yield decoded
    else:
        with original:
            yield original


def load_audio(path):
    with decoded_audio(path) as source:
        check_format(source.samplerate, source.channels)
        limit = MAX_SAMPLES // source.channels
        if source.frames > limit:
            raise ValueError("The audio exceeds the graph's decoded sample budget (32 million samples).")
        return Audio(source.read(limit + 1, dtype="float32", always_2d=True).T, source.samplerate)


def write_audio_preview(path, target):
    import soundfile as sf

    try:
        original = sf.SoundFile(path)
    except sf.LibsndfileError:
        ffmpeg_to_wav(path, target, "pcm_s16le", MAX_PLAYBACK_BYTES)
        with sf.SoundFile(target) as preview:
            check_format(preview.samplerate, preview.channels)
            if not preview.frames:
                raise ValueError("The audio stream is empty.")
        return
    with original as source:
        check_format(source.samplerate, source.channels)
        if not source.frames:
            raise ValueError("The audio stream is empty.")
        if source.frames * source.channels * 2 > MAX_PLAYBACK_BYTES:
            raise ValueError("The decoded audio preview exceeds 512 MB.")
        with sf.SoundFile(target, "w", samplerate=source.samplerate, channels=source.channels,
                          format="WAV", subtype="PCM_16") as preview:
            for block in source.blocks(blocksize=65536, dtype="float32", always_2d=True):
                preview.write(block)
