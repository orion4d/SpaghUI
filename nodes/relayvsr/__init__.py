"""Native RelayVSR nodes for video files and SpaghUI image sequences."""

from diffusion.extensions import register
from diffusion.relayvsr import Backend, condition, decode
from utility_fields import control, flag, number, slot, text, utility

register("relayvsr", Backend())


def prepare(model, images, file, local_video, include_audio, *, checkpoint):
    from diffusion.minimax_h3.reference_input import VideoReferenceFile, load_reference_video

    if images is None:
        if local_video.strip():
            from app_paths import PROJECT_ROOT
            from pathlib import Path

            # Only read a file in the designated input folder, even for imported graphs.
            root = PROJECT_ROOT / "data" / "inputs" / "RelayVSR"
            name = local_video.strip()
            if any(c in name for c in ("/", chr(92), ":", chr(0))) or Path(name).suffix.lower() not in {
                ".mp4",
                ".mov",
                ".mkv",
                ".webm",
                ".avi",
                ".m4v",
            }:
                raise ValueError("Enter a video filename from data/inputs/RelayVSR, without a path.")
            candidate = (root / name).resolve()
            if candidate.parent != root.resolve() or not candidate.is_file():
                raise ValueError(f"Missing video in data/inputs/RelayVSR: {name}")
            images = VideoReferenceFile(candidate, include_audio)
        elif file:
            images = load_reference_video(file, include_audio)
        else:
            raise ValueError(
                "Choose a video file, enter a filename from data/inputs/RelayVSR or connect a source."
            )
    elif isinstance(images, VideoReferenceFile) and not include_audio:
        images = VideoReferenceFile(images.path, False)
    return condition(model, images, checkpoint=checkpoint)


NODES = {
    "relayvsr_conditioning": utility(
        "RelayVSR Conditioning",
        "Conditioning",
        prepare,
        (
            slot("model", "Model", "diffusion_model"),
            slot("images", "Video / Frames", "video", optional=True, accepts=("video", "image")),
            control("file", "Video file", "file", "", socket=False, accept=".mp4,.mov,.mkv,.webm,.avi,.m4v"),
            text("local_video", "Local filename", "", socket=False, maximum=255),
            flag("include_audio", "Include audio", True, socket=False),
        ),
        (("out", "Positive", "conditioning"), ("latent", "Latent", "latent")),
        category="Diffusion",
        icon="◈",
        volatile=True,
        collects=True,
        uses_checkpoint=True,
        description="For videos over 32 MiB, place the video in data/inputs/RelayVSR and enter its filename. Priority: connected source, local filename, uploaded file. Connect the same diffusion model to KSampler. Euler, Simple, 1 step, CFG 1, denoise 1. No text encoder.",
    ),
    "relayvsr_decode": utility(
        "RelayVSR Decode",
        "Latents",
        decode,
        (
            slot("vae", "Flash VAE", "vae"),
            slot("latent", "Latent", "latent"),
            number("detail", "Detail (%)", 100, minimum=0, maximum=100, step=1),
        ),
        (("out", "Frames", "image"), ("audio", "Audio", "audio"), ("fps", "FPS", "number")),
        category="Diffusion",
        icon="▧",
        volatile=True,
        collects=True,
        uses_checkpoint=True,
        description="Use a matching RelayVSR Flash VAE. Detail controls the residual added to bicubic. The latent carries the original source. File inputs pass audio and FPS through. Image sequences default to 24 FPS.",
    ),
}
