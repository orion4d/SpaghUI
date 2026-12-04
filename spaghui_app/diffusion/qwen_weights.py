"""Load Qwen Image 2.1 Turbo components from the local single-file checkpoints."""

import json
from pathlib import Path

from .cuda import configure_cuda_dlls

configure_cuda_dlls()

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

from .convrot import ConvRotEmbedding, ConvRotLinear, ConvRotW4A4Linear


CONFIG = Path(__file__).resolve().parent / "assets" / "qwen-image-2.1"


def config(component):
    path = CONFIG / component / "config.json"
    if not path.is_file():
        raise ValueError("Qwen Image 2.1 configuration is missing. See the diffusion setup in the README.")
    return json.loads(path.read_text(encoding="utf-8"))


class FusedFeedForward(nn.Module):
    def __init__(self, original, gate_up):
        super().__init__()
        self.gate_up = gate_up
        self.out = original.out
        if gate_up.out_features != original.gate_layer.out_features + original.proj.out_features:
            raise ValueError("The Qwen fused feed-forward dimensions do not match the checkpoint.")

    def forward(self, hidden):
        packed = self.gate_up(hidden)
        if isinstance(self.out, ConvRotLinear):
            return self.out(packed, input_act="swiglu")
        gate, up = packed.chunk(2, dim=-1)
        return self.out(F.silu(gate) * up)


def load_weights(model, checkpoint, keys, source_name, device, checkpoint_cb, *, squeeze_time=False,
                 linear_loader=ConvRotLinear.from_checkpoint, prepare=None, fp32_norm=False):
    # Members are initially on meta. Assign the final tensors directly without
    # allocating floating-point copies of the packed linear weights.
    for index, (name, module) in enumerate(list(model.named_modules())):
        if index % 16 == 0:
            checkpoint_cb()
        if not isinstance(module, (nn.Linear, nn.Embedding)):
            continue
        source = source_name(name + ".weight")
        if source is None or source.removesuffix(".weight") + ".comfy_quant" not in keys:
            continue
        loader = ConvRotEmbedding.from_checkpoint if isinstance(module, nn.Embedding) else linear_loader
        loaded = loader(checkpoint, source.removesuffix(".weight"))
        shape = ((loaded.out_features, loaded.in_features)
                 if isinstance(loaded, ConvRotW4A4Linear) else loaded.weight.shape)
        if shape != module.weight.shape:
            raise ValueError(f"Shape mismatch for {source}.")
        model.set_submodule(name, loaded.to(device=device))

    state = {}
    for index, (name, target) in enumerate(model.state_dict().items()):
        if index % 16 == 0:
            checkpoint_cb()
        if not target.is_meta:
            state[name] = target
            continue
        source = source_name(name)
        if source not in keys:
            raise ValueError(f"Missing Qwen tensor: {name}.")
        weight = checkpoint.get_tensor(source)
        if squeeze_time and weight.ndim == 5 and target.ndim == 4:
            weight = weight.squeeze(2)
        if prepare is not None:
            weight = prepare(name, weight, target)
        if weight.shape != target.shape or not weight.is_floating_point():
            raise ValueError(f"Unexpected Qwen tensor shape or dtype for {source}.")
        dtype = torch.float32 if fp32_norm and ".norm" in name else torch.bfloat16
        state[name] = weight.to(device=device, dtype=dtype)
    model.load_state_dict(state, assign=True)
    return model.eval().requires_grad_(False)


def load_transformer(path, device, checkpoint_cb):
    from diffusers import QwenImage21Transformer2DModel

    with torch.device("meta"):
        model = QwenImage21Transformer2DModel.from_config(config("transformer"))
    # Rebuild the frequency tables that the checkpoint does not store.
    model.pos_embed = type(model.pos_embed)(model.pos_embed.theta, model.pos_embed.axes_dim)
    time_proj = model.time_text_embed.time_proj
    model.time_text_embed.time_proj = type(time_proj)(time_proj.timestep_dim, time_factor=time_proj.time_factor).to(device)
    with safe_open(path, framework="pt", device="cpu") as weights:
        keys = set(weights.keys())
        for index, block in enumerate(model.transformer_blocks):
            checkpoint_cb()
            name = f"transformer_blocks.{index}.img_mlp.gate_up"
            fused = ConvRotLinear.from_checkpoint(weights, name).to(device=device)
            block.img_mlp = FusedFeedForward(block.img_mlp, fused)
        return load_weights(model, weights, keys, lambda key: key, device, checkpoint_cb)


def load_text_encoder(path, device, checkpoint_cb):
    from transformers import Qwen3VLTextConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel

    structure = Qwen3VLTextConfig(**config("text_encoder")["text_config"], attn_implementation="sdpa")
    with torch.device("meta"):
        model = Qwen3VLTextModel(structure)
    model.rotary_emb = type(model.rotary_emb)(config=structure, device=device)
    # The conditioning uses the last decoder layer before RMSNorm.
    model.norm = nn.Identity()
    with safe_open(path, framework="pt", device="cpu") as weights:
        result = load_weights(model, weights, set(weights.keys()), lambda key: "model." + key,
                              device, checkpoint_cb)
    return result


RESIDUAL_NAMES = {"0": "norm1", "2": "conv1", "3": "norm2", "6": "conv2"}


def vae_key(source):
    part = source.split(".")
    if part[0] in ("conv1", "conv2"):
        part[0] = "quant_conv" if part[0] == "conv1" else "post_quant_conv"
    elif part[1] == "conv1":
        part[1] = "conv_in"
    elif part[1] == "head":
        part[1:3] = ["norm_out" if part[2] == "0" else "conv_out"]
    elif part[1] == "middle":
        part[1:3] = (["mid_block", "attentions", "0"] if part[2] == "1"
                     else ["mid_block", "resnets", str(int(part[2]) // 2)])
    elif part[1] in {"upsamples", "downsamples"}:
        direction = part[1]
        part[1] = "up_blocks" if direction == "upsamples" else "down_blocks"
        if part[4] in {"0", "1", "2"} and part[5] in {"residual", "shortcut"}:
            part[3] = "resnets"
        else:
            part[3:5] = ["upsampler" if direction == "upsamples" else "downsampler"]
    if "residual" in part:
        at = part.index("residual")
        part[at:at + 2] = [RESIDUAL_NAMES[part[at + 1]]]
    if "shortcut" in part:
        part[part.index("shortcut")] = "conv_shortcut"
    return ".".join(part)


def load_vae(path, device, checkpoint_cb, *, encode=False):
    from diffusers import AutoencoderKLQwenImage21

    with torch.device("meta"):
        model = AutoencoderKLQwenImage21.from_config(config("vae"))
    # Load just the weights needed for the selected direction.
    if encode:
        model.decoder = model.post_quant_conv = None
    else:
        model.encoder = model.quant_conv = None
    with safe_open(path, framework="pt", device="cpu") as weights:
        keys = set(weights.keys())
        mapping = {vae_key(name): name for name in keys}
        load_weights(model, weights, keys, mapping.get, device, checkpoint_cb, squeeze_time=True)
    return model.to(memory_format=torch.channels_last)
