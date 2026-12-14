"""RelayVSR checkpoint detection. No torch or GPU work during discovery."""

import json
from dataclasses import dataclass

from ..values import QwenConditioning, QwenLatent, component


def keyframes(count):
    if count < 1:
        raise ValueError("RelayVSR needs at least one frame.")
    return (*range(0, count - 1, 15), count - 1)


def model_info(file, keys, kind):
    if kind == "diffusion_model":
        for prefix in ("", "model.diffusion_model."):
            key = prefix + "lq_proj_in.conv1.weight"
            if key in keys and prefix + "positive_conditioning" in keys:
                if prefix + "blocks.29.self_attn.q.weight" not in keys:
                    raise ValueError("RelayVSR requires the Comfy-Org 5B single-file checkpoint.")
                dims = tuple(file.get_slice(key).get_shape())
                for factor in (2, 4):
                    if dims == (768, 3 * (4 * factor) ** 2, 1, 1):
                        return factor, prefix
                raise ValueError("Unsupported RelayVSR guide projection.")
    elif kind == "vae" and {"lr_encoder.layers.0.weight", "condition_encoder.projection.weight"} <= keys:
        config = json.loads((file.metadata() or {}).get("config", "{}"))
        scale = config.get("upscale_factor") if isinstance(config, dict) else None
        if type(scale) is not int or scale not in (2, 4):
            raise ValueError("RelayVSR Flash needs x2 or x4 upscale_factor metadata.")
        return scale, ""
    return None


def inspect_checkpoint(spec, kind):
    from safetensors import safe_open

    spec = component(spec, kind)
    with safe_open(spec.path, framework="pt", device="cpu") as f:
        info = model_info(f, set(f.keys()), kind)
        if not info:
            raise ValueError("Select a RelayVSR diffusion model and matching Flash VAE.")
        scale, prefix = info
        positive = (
            f.get_tensor(prefix + "positive_conditioning").clone() if kind == "diffusion_model" else None
        )
    return spec, scale, positive


@dataclass(frozen=True)
class RelayLatent(QwenLatent):
    family: str = "relayvsr"
    source: object = None
    scale: int = 2
    indices: tuple = ()
    signature: object = None

    @property
    def shape(self):
        def dim(size):
            return 2 * ((size + 31) // 32)

        return 1, 48, len(self.indices), dim(self.height), dim(self.width)


@dataclass(frozen=True)
class RelayCondition(QwenConditioning):
    family: str = "relayvsr"
    source: object = None


def condition(model, images, *, checkpoint):
    from .media import read_source

    spec, factor, positive = inspect_checkpoint(model, "diffusion_model")
    if spec.loras:
        raise ValueError("Use the original RelayVSR checkpoint without a LoRA.")
    if tuple(positive.shape) != (512, 4096):
        raise ValueError("Invalid RelayVSR conditioning.")
    source = read_source(images, checkpoint)
    width, height = source.width * factor, source.height * factor
    if width * height > 40000000:
        raise ValueError("RelayVSR output exceeds the SpaghUI 40 MP frame limit.")
    latent = RelayLatent(
        width, height, source=source, scale=factor, indices=keyframes(source.count), signature=spec.identity
    )
    return RelayCondition(spec.identity, positive.unsqueeze(0), source=source), latent


def decode(vae, latent, detail, *, checkpoint):
    from graph_values import Series

    from .. import qwen_runtime
    from .media import FrameStore
    from .runtime import decode_frames

    spec, scale, _ = inspect_checkpoint(vae, "vae")
    if not isinstance(latent, RelayLatent) or latent.samples is None:
        raise ValueError("Connect the sampled RelayVSR latent.")
    if latent.scale != scale:
        raise ValueError(
            f"RelayVSR x{latent.scale} requires its x{latent.scale} Flash VAE, received x{scale}."
        )
    if not 0 <= detail <= 100:
        raise ValueError("RelayVSR detail must be between 0 and 100 percent.")
    store = FrameStore()
    try:
        decode_frames(qwen_runtime(), spec, latent, detail / 100.0, checkpoint, store.append)
        if store.count != latent.source.count:
            raise ValueError("Incomplete RelayVSR output.")
        return Series(store.count, store.image), latent.source.audio, latent.source.fps
    except BaseException:
        store.close()
        raise


class Backend:
    label = "RelayVSR"

    @staticmethod
    def matches(file, keys, kind):
        return model_info(file, keys, kind) is not None

    @staticmethod
    def begin():
        from ..wan22 import WanBackend

        WanBackend.begin()

    @staticmethod
    def sample(*args, **kwargs):
        from .runtime import sample

        return sample(*args, **kwargs)

    @staticmethod
    def decode(*args, **kwargs):
        raise ValueError("Use RelayVSR Decode with the matching Flash VAE.")

    @staticmethod
    def encode_image(*args, **kwargs):
        raise ValueError("Flash VAE is only used for RelayVSR decoding.")
