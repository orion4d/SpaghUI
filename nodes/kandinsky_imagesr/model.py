"""Original 4B ImageSR only, adapted from kandinskylab/kandinsky-image-sr (MIT).
See licenses/kandinsky-image-sr.txt for attribution and license.
"""
import json
from pathlib import Path

import torch
from accelerate import init_empty_weights
from diffusers import AutoencoderKL
from diffusers.models.transformers.transformer_kandinsky import (
    Kandinsky5Attention, Kandinsky5FeedForward, Kandinsky5OutLayer, Kandinsky5RoPE3D,
    Kandinsky5VisualEmbeddings, fractal_flatten, fractal_unflatten,
)
from safetensors.torch import load_file
from torch import nn


class Block(nn.Module):
    """The zero-text cross-attention and visual modulation are already baked in the checkpoint."""

    def __init__(self, dim, ff, head, steps):
        super().__init__()
        self.register_buffer("visual_modulation_table", torch.empty(steps, 6 * dim, dtype=torch.bfloat16))
        self.register_buffer("xattn_bias_table", torch.empty(steps, dim))
        self.self_attention_norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.self_attention = Kandinsky5Attention(dim, head)
        self.feed_forward_norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.feed_forward = Kandinsky5FeedForward(dim, ff)

    def forward(self, x, rope, index):
        attn, ff = self.visual_modulation_table[index].view(1, 1, -1).chunk(2, dim=-1)
        shift, scale, gate = attn.chunk(3, dim=-1)
        y = self.self_attention_norm(x.float()) * (1 + scale.float()) + shift.float()
        y = self.self_attention(y.type_as(x), rotary_emb=rope, sparse_params=None)
        x = (x.float() + gate.float() * y.float()).type_as(x)
        x = (x.float() + self.xattn_bias_table[index]).type_as(x)
        shift, scale, gate = ff.chunk(3, dim=-1)
        y = self.feed_forward_norm(x.float()) * (1 + scale.float()) + shift.float()
        y = self.feed_forward(y.type_as(x))
        return (x.float() + gate.float() * y.float()).type_as(x)


class ImageSR(nn.Module):
    def __init__(self, config):
        super().__init__()
        dim, axes = config["model_dim"], config["axes_dims"]
        self.patch = tuple(config["patch_size"])
        self.steps = config["baked_timesteps"]
        self.visual_embeddings = Kandinsky5VisualEmbeddings(config["in_visual_dim"], dim, self.patch)
        self.visual_rope_embeddings = Kandinsky5RoPE3D(axes)
        self.visual_transformer_blocks = nn.ModuleList(
            Block(dim, config["ff_dim"], sum(axes), len(self.steps))
            for _ in range(config["num_visual_blocks"])
        )
        self.out_layer = Kandinsky5OutLayer(dim, config["time_dim"], config["out_visual_dim"], self.patch)
        self.register_buffer("time_embed_table", torch.empty(len(self.steps), config["time_dim"]))

    def forward(self, latent, index, checkpoint):
        x = self.visual_embeddings(latent)
        shape = x.shape[:-1]
        pos = tuple(torch.arange(length, device=x.device) for length in shape[1:])
        rope = self.visual_rope_embeddings(shape, pos)
        x, rope = fractal_flatten(x, rope, shape)
        for i, block in enumerate(self.visual_transformer_blocks):
            if i % 10 == 0:
                checkpoint()
            x = block(x, rope, index)
        x = fractal_unflatten(x, shape)
        return self.out_layer(x, None, self.time_embed_table[index:index + 1])


def load_component(path, kind, checkpoint):
    config = json.loads(Path(__file__).with_name(kind + "_config.json").read_text(encoding="utf-8"))
    # Keep generated RoPE buffers on CPU. Only parameters start on meta.
    with init_empty_weights(include_buffers=False):
        model = ImageSR(config) if kind == "transformer" else AutoencoderKL.from_config(config)
    state = load_file(str(path), device="cpu")
    # The source checkpoint deliberately stores its bias and time tables in FP32.
    fp32 = {"time_embed_table", "out_layer.modulation.out_layer.weight", "out_layer.modulation.out_layer.bias"}
    for key, tensor in state.items():
        full = key in fp32 or key.endswith(".xattn_bias_table")
        if tensor.dtype != (torch.float32 if full else torch.bfloat16):
            raise ValueError(f"Select the original Kandinsky ImageSR 2.0 BF16 {kind} in Model Manager.")
    try:
        model.load_state_dict(state, strict=True, assign=True)
    except RuntimeError as exc:
        raise ValueError(f"Incompatible ImageSR {kind} weights. Use the 4B BF16 bundle in Model Manager.") from exc
    del state
    model.requires_grad_(False).eval()
    checkpoint()
    # Transfer one block at a time so a cold load remains interruptible.
    if kind == "transformer":
        for block in model.visual_transformer_blocks:
            checkpoint()
            block.to("cuda")
    return model.to("cuda")


def predictor(transformer_path, vae_path, timestep, checkpoint):
    transformer = load_component(transformer_path, "transformer", checkpoint)
    vae = load_component(vae_path, "vae", checkpoint)
    index = transformer.steps.index(timestep)
    scale = vae.config.scaling_factor

    def predict(pixels):
        z = vae.encode((pixels * 2 - 1).to("cuda", torch.bfloat16)).latent_dist.mode().float() * scale
        latent = z.permute(0, 2, 3, 1).unsqueeze(1).bfloat16()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            delta = transformer(latent, index, checkpoint)
        corrected = z - timestep * delta.squeeze(1).permute(0, 3, 1, 2).float()
        checkpoint()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            decoded = vae.decode((corrected / scale).bfloat16()).sample
        return (decoded.float().clamp(-1, 1) + 1) * 0.5

    return predict
