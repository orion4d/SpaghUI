"""Video muxing with the system FFmpeg installation."""
from nodes.secret_static_image_video_muxer.implementation import FORMATS, Path, TemporaryDirectory, get_output_directory, output_path, tool, write_audio


class OrionHybridMuxer:
    def mux_hybrid(self, video_path, audio, filename_prefix, sub_folder, add_timestamp, force_execution_seed):
        source = Path(video_path)
        demuxer = FORMATS.get(source.suffix.lower())
        if demuxer is None:
            raise ValueError("Choose an MP4, MOV, AVI, MKV, or WebM video.")
        output = output_path(filename_prefix, sub_folder, add_timestamp, ".mp4")
        duration = float(tool("ffprobe", ["-v", "error", "-f", demuxer, "-show_entries", "format=duration",
                                          "-of", "csv=p=0", str(source)]))
        if not 0 < duration <= 180:
            raise ValueError("Video duration must be between 0 and 180 seconds.")
        with TemporaryDirectory(dir=get_output_directory()) as folder:
            track = Path(folder) / "audio.wav"
            audio_duration = write_audio(audio, track)
            length = max(duration, audio_duration)
            transform = "pad=ceil(iw/2)*2:ceil(ih/2)*2,tpad=stop_mode=clone:stop_duration=" + str(max(0, length - duration))
            tool("ffmpeg", ["-v", "error", "-y", "-f", demuxer, "-i", str(source), "-i", str(track),
                            "-map", "0:v:0", "-map", "1:a:0", "-vf", transform, "-af", "apad",
                            "-t", str(length), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                            str(output)])
        return (str(output),)
