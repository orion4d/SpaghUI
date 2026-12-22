"""Native RIFE frame interpolation for SpaghUI."""
from utility_fields import choice, control, flag, number, slot, utility

from .picker import MODELS, ROUTES, VIDEO_EXTENSIONS

__version__ = "DEV6"


def _run(frames, audio, upload, _label, *args, checkpoint):
    from .pipeline import interpolate
    return interpolate(frames, audio, upload, *args, check=checkpoint)


NODE = utility(
    "RIFE Interpolation", "Video", _run, (
        slot("images", "Video / Frames", "video", optional=True, accepts=("video", "image")),
        slot("audio", "Audio", "audio", optional=True),
        control("file", "Video file", "file", "", socket=False, accept=",".join(VIDEO_EXTENSIONS)),
        control("file_label", "Video filename", "text", "", socket=False, hidden=True),
        number("fps", "Sequence FPS", 24, minimum=1, maximum=120),
        choice("path", "Model", MODELS[0][0], MODELS),
        choice("device", "Device", "auto", (("auto", "Auto"), ("cuda", "CUDA"), ("cpu", "CPU"))),
        choice("timing", "Output rate", "multiply", (("multiply", "Multiply FPS"), ("target", "Target FPS"))),
        control("multiplier", "Factor (×)", "number", 2, socket=False, minimum=2, maximum=8, step=1),
        control("target", "Target FPS", "number", 60, socket=False, minimum=1, maximum=120, step="any"),
        choice("resolution", "Motion resolution", "auto",
               (("auto", "Auto"), ("full", "Full"), ("half", "Half"), ("quarter", "Quarter"))),
        control("cut", "Scene cut (%)", "number", 35, socket=False, minimum=0, maximum=100, step=1),
        flag("keep_audio", "Keep audio", True, socket=False),
        choice("batch", "GPU batch", "auto", (("auto", "Auto"), ("1", "1"), ("2", "2"),
                                              ("4", "4"), ("8", "8"), ("16", "16"))),
    ), (("out", "Frames", "image"), ("audio", "Audio", "audio"),
        ("fps", "FPS", "number"), ("count", "Frame count", "number")),
    category="Input and Output", icon="▶", collects=True, uses_checkpoint=True, volatile=True,
    description="Interpolate frames at the original playback speed. Connect frames and set Sequence FPS, "
                "or browse for a constant-rate video. Browse supports large files. Browser uploads are limited to 32 MiB. "
                "Connected inputs take priority. File FPS is automatic. Scene cut skips interpolation at large changes (0 disables it). "
                "GPU batch limits simultaneous interpolations on CUDA. Auto uses up to 8. "
                "Connect Frames, Audio and FPS to Build Video. Up to 120 FPS and 10,000 output frames.",
)
