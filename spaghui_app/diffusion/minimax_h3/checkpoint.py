"""Read the H3 checkpoint contract without materializing the model."""
from collections import Counter
from dataclasses import dataclass, asdict
import json
import re


_SIGNATURE = ("video_patch_proj.weight", "audio_patch_proj.weight", "condition_proj.weight")


def model_prefix(keys):
    keys = set(keys)
    matches = [p for p in ("", "model.diffusion_model.", "diffusion_model.", "model.")
               if all(p + k in keys for k in _SIGNATURE)]
    if len(matches) > 1:
        raise ValueError("Ambiguous H3 checkpoint prefix.")
    return matches[0] if matches else None


def quant_config(checkpoint, key):
    tensor = checkpoint.get_slice(key)
    shape = tensor.get_shape()
    if len(shape) != 1 or shape[0] > 4096 or tensor.get_dtype() != "U8":
        raise ValueError(f"Invalid quantization metadata: {key}")
    result = json.loads(bytes(checkpoint.get_tensor(key).tolist()))
    if not isinstance(result, dict) or not isinstance(result.get("format"), str):
        raise ValueError(f"Invalid quantization format: {key}")
    return result


GROUPED_INT8_BITS = {"asym_w4a8_int8": 4, "w6a8_int8": 6}


def grouped_matrix_shape(shape, config):
    bits = GROUPED_INT8_BITS.get(config.get("format"))
    if bits is None or len(shape) != 2 or min(shape) < 1 or shape[1] * 8 % bits:
        raise ValueError(f"Invalid grouped INT8 packed shape: {shape}")
    return shape[0], shape[1] * 8 // bits


def matrix_shape(checkpoint, key, keys):
    shape = checkpoint.get_slice(key).get_shape()
    if len(shape) != 2 or min(shape) < 1:
        raise ValueError(f"Invalid matrix shape: {key}")
    qkey = key.removesuffix(".weight") + ".comfy_quant"
    if qkey in keys:
        q = quant_config(checkpoint, qkey)
        if q["format"] in GROUPED_INT8_BITS:
            return grouped_matrix_shape(shape, q)
        if q["format"] in {"convrot_w4a4", "convrot_w4a8"}:
            return shape[0], shape[1] * 2
        if q["format"] not in {"int8_tensorwise", "float8_e4m3fn", "float8_e5m2"}:
            raise ValueError(f"Unknown matrix packing: {q['format']} ({key})")
    return tuple(shape)


@dataclass(frozen=True)
class H3Config:
    prefix: str
    hidden: int
    text_width: int
    heads: int
    head_dim: int
    ffn: int
    layers: int
    refiner_layers: int
    time_width: int
    time_grid: int | None
    pdd_steps: int
    rope_frequencies: int
    gate_compress: bool


def inspect_dit(checkpoint):
    keys = set(checkpoint.keys())
    prefix = model_prefix(keys)
    if prefix is None:
        raise ValueError("Not a recognized H3 audio-video transformer checkpoint.")

    def shape(name):
        key = prefix + name
        if key not in keys:
            raise ValueError(f"Missing H3 tensor: {key}")
        return tuple(checkpoint.get_slice(key).get_shape())

    def mat(name):
        if prefix + name not in keys:
            raise ValueError(f"Missing H3 matrix: {prefix + name}")
        return matrix_shape(checkpoint, prefix + name, keys)

    def depth(group):
        pattern = re.compile(re.escape(prefix + group) + r"(\d+)\.")
        ids = sorted({int(m.group(1)) for k in keys if (m := pattern.match(k))})
        if ids != list(range(len(ids))):
            raise ValueError(f"Non-contiguous H3 block indices: {group}")
        return len(ids)

    hidden, patch = mat("video_patch_proj.weight")
    if patch != 96 or mat("audio_patch_proj.weight") != (hidden, 32):
        raise ValueError("Unexpected H3 video/audio input projections.")
    text_out, text_width = mat("condition_proj.weight")
    if text_out != hidden:
        raise ValueError("Unexpected H3 text projection.")
    norm = shape("blocks.0.attn.q_norm.weight")
    if len(norm) != 1 or not norm[0] or norm != shape("blocks.0.attn.k_norm.weight"):
        raise ValueError("Invalid H3 Q/K normalization dimensions.")
    qkv_out, qkv_in = mat("blocks.0.attn.qkv_proj.weight")
    if qkv_out % (3*norm[0]) or qkv_in != hidden:
        raise ValueError("Invalid H3 QKV dimensions.")
    ff_out, ff_in = mat("blocks.0.mlp.fc1.weight")
    if ff_out % 2 or ff_in != hidden or mat("blocks.0.mlp.fc2.weight") != (hidden, ff_out//2):
        raise ValueError("Invalid H3 feed-forward dimensions.")
    v_out, v_in = mat("final_layer.video_out.weight")
    a_out, a_in = mat("final_layer.audio_out.weight")
    if v_out % 96 or a_out % 32 or v_out//96 != a_out//32 or v_in != hidden or a_in != hidden:
        raise ValueError("Invalid H3 output head dimensions.")
    pdd = v_out//96
    metadata = checkpoint.metadata() or {}
    if "config" in metadata:
        declared = json.loads(metadata["config"]).get("transformer", {}).get("pdd_steps")
        if declared is not None and declared != pdd:
            raise ValueError("H3 PDD metadata disagrees with output heads.")
    grid = None
    if prefix + "adaln_t_table" in keys:
        grid, time_width = shape("adaln_t_table")
        if grid < 2 or time_width < 1:
            raise ValueError("Invalid H3 AdaLN curve dimensions.")
    else:
        time_width, _ = mat("time_embedder.proj_out.weight")
    rope_shape = shape("rope.inv_freq")
    if len(rope_shape) != 1 or not rope_shape[0]:
        raise ValueError("Invalid H3 RoPE frequencies.")
    return H3Config(prefix, hidden, text_width, qkv_out//(3*norm[0]), norm[0], ff_out//2,
                    depth("blocks."), depth("token_refiner.blocks."), time_width, grid, pdd,
                    rope_shape[0], prefix + "blocks.0.attn.to_gate_compress.weight" in keys)


def summarize(path):
    from .safetensors_io import open_h3_checkpoint
    with open_h3_checkpoint(path) as ckpt:
        keys = set(ckpt.keys())
        formats = Counter()
        examples = {}
        for k in sorted(keys):
            if k.endswith(".comfy_quant"):
                cfg = quant_config(ckpt, k)
                kind = cfg["format"]
                formats[kind] += 1
                if kind not in examples:
                    root = k.removesuffix(".comfy_quant")
                    examples[kind] = {"key": root, "config": cfg, "tensors": {
                        name: {"shape": ckpt.get_slice(name).get_shape(), "dtype": ckpt.get_slice(name).get_dtype()}
                        for name in (root+".weight", root+".weight_scale", root+".bias") if name in keys}}
        result = {"path": str(path), "tensor_count": len(keys), "quantizations": dict(formats),
                  "quant_examples": examples, "metadata_keys": sorted((ckpt.metadata() or {}).keys())}
        if model_prefix(keys) is not None:
            try:
                result["transformer"] = asdict(inspect_dit(ckpt))
            except (ValueError, KeyError, TypeError) as exc:
                result["transformer_error"] = str(exc)
        else:
            result["representative_tensors"] = {k: {"shape": ckpt.get_slice(k).get_shape(), "dtype": ckpt.get_slice(k).get_dtype()}
                for k in sorted(keys)[:20] if not k.endswith(".comfy_quant")}
            # Useful for encoder/decoder identification, without loading weights.
            result["embedding_tensors"] = {k: ckpt.get_slice(k).get_shape() for k in sorted(keys) if k.endswith("embed_tokens.weight")}
        return result
