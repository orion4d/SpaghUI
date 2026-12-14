"""Read local split safetensors without instantiating a second set of weights."""

import html
from functools import lru_cache
from pathlib import Path

import torch
from safetensors import safe_open
from studio_log import log

from ..convrot import ConvRotEmbedding, ConvRotLinear
from .model import WanTI2V
from .umt5 import T5Encoder
from .vae import VideoVAE


@lru_cache(maxsize=1)
def tokenizer():
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(Path(__file__).with_name("tokenizer.json")))


def tokenize(prompt):
    text = " ".join(html.unescape(html.unescape(prompt)).split())
    ids = tokenizer().encode(text).ids
    if len(ids) > 512:
        log.warning("Wan 2.2 · Prompt truncated to 512 tokens.")
        ids = ids[:511] + [1]
    return ids


def text_name(key):
    if key == "token_embedding.weight":
        return "shared.weight"
    if key == "norm.weight":
        return "encoder.final_layer_norm.weight"
    _, index, suffix = key.split(".", 2)
    if suffix.startswith("attn."):
        suffix = "0.SelfAttention." + suffix[5:]
    else:
        suffix = {
            "norm1.weight": "0.layer_norm.weight",
            "norm2.weight": "1.layer_norm.weight",
            "pos_embedding.embedding.weight": "0.SelfAttention.relative_attention_bias.weight",
            "ffn.gate.0.weight": "1.DenseReluDense.wi_0.weight",
            "ffn.fc1.weight": "1.DenseReluDense.wi_1.weight",
            "ffn.fc2.weight": "1.DenseReluDense.wo.weight",
        }[suffix]
    return f"encoder.block.{index}.layer.{suffix}"


def build(which):
    with torch.device("meta"):
        if which in ("relay2", "relay4"):
            from ..relayvsr.dit import RelayWan

            return RelayWan(int(which[-1]))
        if which in ("flash2", "flash4"):
            from ..relayvsr.flash import Flash

            return Flash(int(which[-1]))
        if which == "text":
            return T5Encoder(256384, 4096, 4096, 10240, 64, 24, 32, shared_pos=False, dropout=0.0)
        if which == "dit":
            return WanTI2V()
        return VideoVAE(which == "encoder")


def load(path, which, check):
    log.info("Wan 2.2 · Loading %s · %s", which, path.name)
    model = build(which)
    state = {}
    with safe_open(path, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        prefix = (
            "model.diffusion_model."
            if which in ("dit", "relay2", "relay4") and "model.diffusion_model.patch_embedding.weight" in keys
            else ""
        )
        packed = 0
        if which in ("dit", "text", "relay2", "relay4"):
            for name, layer in list(model.named_modules()):
                if not isinstance(layer, (torch.nn.Linear, torch.nn.Embedding)):
                    continue
                key = text_name(name + ".weight") if which == "text" else prefix + name + ".weight"
                if key not in keys or f.get_slice(key).get_dtype() != "I8":
                    continue
                check()
                stem = key.removesuffix(".weight")
                if stem + ".comfy_quant" not in keys or stem + ".weight_scale" not in keys:
                    raise ValueError(f"{stem} requires INT8 ConvRot metadata and row scales.")
                if f.get_slice(key).get_shape() != list(layer.weight.shape):
                    raise ValueError(f"Incorrect INT8 dimensions for {stem}.")
                cls = ConvRotEmbedding if isinstance(layer, torch.nn.Embedding) else ConvRotLinear
                projection = cls.from_checkpoint(f, stem)
                if (getattr(layer, "bias", None) is None) != (projection.bias is None):
                    raise ValueError(f"Incorrect INT8 bias for {stem}.")
                model.set_submodule(name, projection)
                packed += 1
        if packed:
            log.info("Wan 2.2 · %d packed INT8 ConvRot modules · comfy-kitchen", packed)
        # Reuse the registered packed buffers without materializing dense copies.
        state.update(model.named_buffers())
        for i, (name, expected) in enumerate(model.named_parameters()):
            if i % 8 == 0:
                check()
            key = text_name(name) if which == "text" else prefix + name
            if key not in keys or f.get_slice(key).get_shape() != list(expected.shape):
                raise ValueError(
                    f"Wan 2.2 · {path.name} · missing or incompatible {key}, expected {tuple(expected.shape)}."
                )
            value = f.get_tensor(key)
            dtype = (
                torch.float32
                if name.startswith(
                    ("patch_embedding.", "time_embedding.", "time_projection.", "head.modulation")
                )
                or name.endswith(".modulation")
                else torch.bfloat16
            )
            if value.dtype == torch.float8_e4m3fn and which == "text":
                scale = key.removesuffix("weight") + "scale_weight"
                if scale not in keys or f.get_tensor(scale).numel() != 1:
                    raise ValueError(f"Use UMT5 XXL FP16 or FP8 scaled (missing {scale}).")
                value = value.to(dtype).mul_(f.get_tensor(scale).float().item())
            elif value.dtype not in (torch.float16, torch.bfloat16, torch.float32):
                raise ValueError(
                    f"Unsupported Wan 2.2 tensor {key} ({value.dtype}). Choose FP16, UMT5 scaled FP8 or INT8 ConvRot."
                )
            state[name] = value.to(dtype)
    model.load_state_dict(state, strict=True, assign=True)
    model.requires_grad_(False).eval()
    return model
