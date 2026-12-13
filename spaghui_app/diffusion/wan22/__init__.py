"""Wan 2.2 TI2V 5B integration. Leave torch unloaded during node discovery."""

from dataclasses import dataclass
from math import isfinite

from ..values import QwenLatent, component


@dataclass(frozen=True)
class WanLatent(QwenLatent):
    family: str = "wan22"
    frames: int = 17
    shift: float = 5.0
    first: object = None
    vae_id: object = None

    @property
    def shape(self):
        return (1, 48, (self.frames - 1) // 4 + 1, self.height // 16, self.width // 16)


def require(value, kind):
    model = component(value, kind)
    if model.family != "wan22":
        expected = {
            "vae": "wan2.2_vae",
            "text_encoder": "UMT5 XXL (INT8 ConvRot, FP16 or scaled FP8)",
            "diffusion_model": "Wan 2.2 TI2V 5B (FP16 or INT8 ConvRot)",
        }[kind]
        raise ValueError(f"Wan 2.2 TI2V 5B expects {expected}, got {model.path.name}.")
    return model


def make_latent(first, vae, width, height, frames, shift, *, checkpoint):
    if any(type(n) not in (int, float) or n % 32 or not 64 <= n <= 2048 for n in (width, height)):
        raise ValueError("Wan 2.2 width and height must be multiples of 32 between 64 and 2048.")
    if type(frames) not in (int, float) or (frames - 1) % 4 or not 5 <= frames <= 1025:
        raise ValueError("Wan 2.2 needs 4n+1 frames, e.g. 17, 33, 49, 81 or 121.")
    width, height, frames = int(width), int(height), int(frames)
    if not isfinite(shift) or shift <= 0:
        raise ValueError("Wan 2.2 shift must be positive.")
    if first is None:
        return WanLatent(width, height, frames=frames, shift=shift)
    from .. import qwen_runtime
    from .run import encode_image

    model = require(vae, "vae")
    image = encode_image(qwen_runtime(), model, first, width, height, checkpoint)
    return WanLatent(width, height, frames=frames, shift=shift, first=image, vae_id=model.identity)


class WanBackend:
    label = "Wan 2.2 TI2V 5B"

    @staticmethod
    def matches(file, keys, kind):
        def has(key, shape):
            return key in keys and tuple(file.get_slice(key).get_shape()) == shape

        if kind == "text_encoder":
            return (
                has("shared.weight", (256384, 4096))
                and "encoder.block.23.layer.0.SelfAttention.relative_attention_bias.weight" in keys
            )
        if kind == "vae":
            return has("conv2.weight", (48, 48, 1, 1, 1)) and has("decoder.conv1.weight", (1024, 48, 3, 3, 3))
        if kind == "diffusion_model":
            for p in ("", "model.diffusion_model."):
                if (
                    has(p + "patch_embedding.weight", (3072, 48, 1, 2, 2))
                    and has(p + "head.head.weight", (192, 3072))
                    and p + "blocks.29.self_attn.q.weight" in keys
                    and p + "blocks.30.self_attn.q.weight" not in keys
                    and p + "lq_proj_in.conv1.weight" not in keys
                ):
                    return True
        return False

    @staticmethod
    def begin():
        from nodes.image_models import runtime

        if runtime._cached is not None:
            runtime.release()

    @staticmethod
    def encode(runtime, model, prompt, check):
        from .run import encode_text

        return encode_text(runtime, model, prompt, check)

    @staticmethod
    def sample(*args, **kwargs):
        from .run import sample

        return sample(*args, **kwargs)

    @staticmethod
    def encode_image(*args, **kwargs):
        raise ValueError("Use Wan 2.2 Video Latent to condition the first frame.")

    @staticmethod
    def decode(*args, **kwargs):
        raise ValueError("Use Wan 2.2 VAE Decode for a video sequence.")
