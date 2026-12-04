"""Load per-row INT8 ConvRot projections from a safetensors checkpoint."""

import json

import torch
from torch import nn


def quantization_config(checkpoint, name):
    config = checkpoint.get_tensor(f"{name}.comfy_quant")
    if config.ndim != 1 or config.dtype != torch.uint8 or config.numel() > 4096:
        raise ValueError(f"Invalid quantization metadata for {name}.")
    config = json.loads(bytes(config.tolist()))
    if not isinstance(config, dict):
        raise ValueError(f"Invalid quantization metadata for {name}.")
    return config


class ConvRotLinear(nn.Module):
    def __init__(self, weight, scale, bias, group_size):
        super().__init__()
        if weight.ndim != 2 or weight.dtype != torch.int8:
            raise ValueError("The ConvRot weight must be a two-dimensional INT8 tensor.")
        self.out_features, self.in_features = weight.shape
        if scale.dtype != torch.float32 or scale.shape not in {(self.out_features,), (self.out_features, 1)}:
            raise ValueError("ConvRot requires one FP32 scale per output row.")
        if (group_size < 4 or group_size & (group_size - 1) or (group_size.bit_length() - 1) % 2
                or self.in_features % group_size):
            raise ValueError("The ConvRot group size must be a power of four that divides the input width.")
        if bias is not None and (bias.shape != (self.out_features,) or not bias.is_floating_point()):
            raise ValueError("The ConvRot bias must be a floating-point vector of output width.")
        self.group_size = group_size
        self.register_buffer("weight", weight.contiguous())
        self.register_buffer("scale", scale.reshape(-1, 1).contiguous())
        self.register_buffer("bias", bias)

    @classmethod
    def from_checkpoint(cls, checkpoint, name):
        config = quantization_config(checkpoint, name)
        params = config.get("params", {})
        if not isinstance(params, dict) or config.get("format") != "int8_tensorwise":
            raise ValueError(f"{name} is not a tensor-wise INT8 projection.")
        if not config.get("convrot", params.get("convrot", False)) or config.get("full_precision_matrix_mult"):
            raise ValueError(f"{name} does not use the INT8 ConvRot path.")
        group = config.get("convrot_groupsize", params.get("convrot_groupsize", 256))
        if type(group) is not int:
            raise ValueError(f"Invalid ConvRot group size for {name}.")
        bias_name = f"{name}.bias"
        return cls(checkpoint.get_tensor(f"{name}.weight"), checkpoint.get_tensor(f"{name}.weight_scale"),
                   checkpoint.get_tensor(bias_name) if bias_name in checkpoint.keys() else None, group)

    def forward(self, values, *, input_act=None):
        from comfy_kitchen import int8_linear

        width = self.in_features * 2 if input_act == "swiglu" else self.in_features
        if values.shape[-1] != width:
            raise ValueError(f"Expected {width} input features.")
        bias = self.bias.to(values.dtype) if self.bias is not None else None
        projected = int8_linear(
            values.reshape(-1, width).contiguous(), self.weight, self.scale, bias=bias,
            out_dtype=values.dtype, convrot=True, convrot_groupsize=self.group_size, input_act=input_act,
        )
        return projected.reshape(*values.shape[:-1], self.out_features)


class ConvRotEmbedding(ConvRotLinear):
    def forward(self, indices):
        from comfy_kitchen.tensor.int8 import TensorWiseINT8Layout

        params = TensorWiseINT8Layout.Params(scale=self.scale, orig_dtype=torch.bfloat16,
                                           orig_shape=self.weight.shape, convrot=True,
                                           convrot_groupsize=self.group_size)
        return TensorWiseINT8Layout.dequantize_embedding(self.weight, params, indices)


class ConvRotW4A4Linear(nn.Module):
    """Keep signed INT4 weights packed and dispatch to the Kitchen W4A4 kernel."""

    def __init__(self, weight, scale, bias, group_size, quant_group_size, linear_dtype):
        super().__init__()
        if weight.ndim != 2 or weight.dtype != torch.int8 or not all(weight.shape):
            raise ValueError("ConvRot W4A4 requires a two-dimensional packed INT8 tensor.")
        self.out_features = weight.shape[0]
        self.in_features = weight.shape[1] * 2
        if scale.dtype != torch.float32 or scale.shape not in {(self.out_features,), (self.out_features, 1)}:
            raise ValueError("ConvRot W4A4 requires one FP32 scale per output row.")
        if (type(group_size) is not int or group_size < 4 or group_size & (group_size - 1)
                or (group_size.bit_length() - 1) % 2 or self.in_features % group_size):
            raise ValueError("The ConvRot group size must be a power of four that divides the input width.")
        if type(quant_group_size) is not int or quant_group_size != 64 or self.in_features % quant_group_size:
            raise ValueError("ConvRot W4A4 requires quant_group_size=64 and a compatible input width.")
        if linear_dtype not in ("int4", "int8"):
            raise ValueError("ConvRot W4A4 linear_dtype must be int4 or int8.")
        if bias is not None and (bias.shape != (self.out_features,) or not bias.is_floating_point()):
            raise ValueError("The ConvRot W4A4 bias must be a floating-point vector of output width.")
        self.group_size = group_size
        self.quant_group_size = quant_group_size
        self.linear_dtype = linear_dtype
        self.register_buffer("weight", weight.contiguous())
        self.register_buffer("scale", scale.reshape(-1).contiguous())
        self.register_buffer("bias", bias)

    @classmethod
    def from_checkpoint(cls, checkpoint, name):
        config = quantization_config(checkpoint, name)
        params = config.get("params", {})
        if not isinstance(params, dict) or config.get("format") != "convrot_w4a4":
            raise ValueError(f"{name} is not a ConvRot W4A4 projection.")
        if config.get("full_precision_matrix_mult", params.get("full_precision_matrix_mult", False)):
            raise ValueError(f"{name} requests full precision matrix multiplication, unsupported for packed W4A4.")
        bias_name = f"{name}.bias"
        return cls(checkpoint.get_tensor(f"{name}.weight"), checkpoint.get_tensor(f"{name}.weight_scale"),
                   checkpoint.get_tensor(bias_name) if bias_name in checkpoint.keys() else None,
                   config.get("convrot_groupsize", params.get("convrot_groupsize", 256)),
                   config.get("quant_group_size", params.get("quant_group_size", 64)),
                   config.get("linear_dtype", params.get("linear_dtype", "int4")))

    def forward(self, values):
        from comfy_kitchen import convrot_w4a4_linear

        if values.shape[-1] != self.in_features:
            raise ValueError(f"Expected {self.in_features} input features.")
        bias = self.bias.to(values.dtype) if self.bias is not None else None
        projected = convrot_w4a4_linear(
            values.reshape(-1, self.in_features).contiguous(), self.weight, self.scale,
            bias=bias, convrot_groupsize=self.group_size, quant_group_size=self.quant_group_size,
            linear_dtype=self.linear_dtype,
        )
        return projected.reshape(*values.shape[:-1], self.out_features)
