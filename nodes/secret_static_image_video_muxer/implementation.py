"""Video muxing with the system FFmpeg installation."""

import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
from PIL import Image

from media_files import get_output_directory


FORMATS = {".mp4": "mov", ".mov": "mov", ".m4v": "mov", ".avi": "avi",
           ".mkv": "matroska", ".webm": "matroska"}


def tool(name, arguments):
    executable = shutil.which(name)
    if executable is None:
        raise ValueError(f"{name} was not found. Add FFmpeg to PATH.")
    try:
        result = subprocess.run([executable, *arguments], capture_output=True, text=True, timeout=180,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"{name} timed out.") from exc
    if result.returncode:
        message = result.stderr.strip().splitlines()
        raise ValueError(message[-1] if message else f"{name} did not complete processing.")
    return result.stdout.strip()


def output_path(filename, folder, timestamp, extension):
    output = Path(get_output_directory()) / folder
    output.mkdir(parents=True, exist_ok=True)
    if timestamp == "Enabled":
        filename += datetime.now().strftime("_%Y-%m-%d_%H-%M-%S")
    return output / (filename + extension)


def write_audio(audio, path):
    waveform = audio["waveform"][0].cpu().numpy()
    sf.write(path, waveform.T, audio["sample_rate"], subtype="PCM_24")
    return waveform.shape[1] / audio["sample_rate"]


class StaticImageVideoMuxer:
    def create_video(self, image, audio, filename_prefix, sub_folder, add_timestamp,
                     force_execution_seed, fps, video_codec):
        codec = video_codec.split()[0]
        suffix, audio_codec = (".mp4", "aac") if codec == "libx264" else (".avi", "libmp3lame")
        output = output_path(filename_prefix, sub_folder, add_timestamp, suffix)
        with TemporaryDirectory(dir=get_output_directory()) as folder:
            still, track = Path(folder) / "image.png", Path(folder) / "audio.wav"
            data = np.clip(image[0].cpu().numpy()[..., :3] * 255, 0, 255).astype(np.uint8)
            Image.fromarray(data).save(still)
            write_audio(audio, track)
            tool("ffmpeg", ["-v", "error", "-y", "-loop", "1", "-framerate", str(fps), "-i", str(still),
                            "-i", str(track), "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                            "-c:v", codec, "-pix_fmt", "yuv420p", "-c:a", audio_codec,
                            "-shortest", str(output)])
        return (str(output),)
