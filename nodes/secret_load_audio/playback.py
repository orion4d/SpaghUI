"""Browser-compatible WAV previews keyed by the imported audio file."""

from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

from media_files import ROOT, upload_path
from sound_values import write_audio_preview


CACHE = ROOT / "cache" / "audio"
LOCK = Lock()


def playback_file(key):
    source = upload_path(key)
    target = CACHE / (key + ".wav")
    with LOCK:
        if target.is_file():
            return target
        CACHE.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=CACHE, suffix=".wav", delete=False) as stream:
            staged = Path(stream.name)
        try:
            write_audio_preview(source, staged)
            staged.replace(target)
        finally:
            staged.unlink(missing_ok=True)
    return target
