"""Packed grouped W4A8/W6A8 H3 projections using Comfy Kitchen's public kernel.

Keep all checkpoint tensors as ordinary module buffers so native DynamicVRAM
accounts for and transfers the packed storage, scales and optional codebook.
Kernel contract: comfy_kitchen.tensor.w4a8_int8 (v0.2.41, Apache-2.0).
"""
import torch
from torch import nn

from ..convrot import ConvRotLinear
from .checkpoint import grouped_matrix_shape


class GroupedInt8Linear(ConvRotLinear):
    """ConvRot projection with grouped scales rather than per-row INT8 weights.

    Share the native ConvRot projection interface (including fused SwiGLU),
    which also makes these projections eligible for the existing LoRA planner.
    """

    def __init__(self, weight, scale, channel, bias, codebook, correction, config):
        nn.Module.__init__(self)
        self.out_features, self.in_features = grouped_matrix_shape(weight.shape, config)
        n, k = self.out_features, self.in_features
        params = config.get('params', {})
        group = config.get('group_size', params.get('group_size', 16))
        rotation = config.get('convrot_groupsize', params.get('convrot_groupsize', 256))
        if (type(group) is not int or group < 4 or (16 % group and group % 16)
                or k % group or type(rotation) is not int or rotation < 4
                or rotation & (rotation - 1) or (rotation.bit_length() - 1) % 2
                or k % rotation or k % 16):
            raise ValueError('Invalid grouped INT8 geometry.')
        if weight.dtype != torch.int8:
            raise ValueError('Grouped INT8 requires packed INT8 storage.')
        if scale.dtype == torch.uint8:
            scale = scale.view(torch.float8_e4m3fn)
        if scale.dtype not in (torch.float32, torch.float8_e4m3fn) or scale.shape != (n, k // group):
            raise ValueError('Invalid grouped INT8 relative scale.')
        if channel.dtype != torch.float32 or channel.shape != (n,):
            raise ValueError('Invalid grouped INT8 channel scale.')
        if bias is not None and (bias.shape != (n,) or not bias.is_floating_point()):
            raise ValueError('Invalid grouped INT8 bias.')
        if codebook is not None and (config['format'] != 'asym_w4a8_int8' or codebook.shape != (16,)):
            raise ValueError('Invalid grouped INT8 codebook.')
        if correction is not None and correction.shape != (k // group, n):
            raise ValueError('Invalid grouped INT8 correction.')
        if config.get('full_precision_matrix_mult', params.get('full_precision_matrix_mult', False)):
            raise ValueError('Full precision matrix multiplication is not supported for packed H3 grouped INT8.')
        self.quant_group_size = group
        self.group_size = rotation
        self.quant_format = config['format']
        for name, value in (('weight', weight), ('scale', scale), ('channel', channel),
                            ('bias', bias), ('codebook', codebook), ('correction', correction)):
            self.register_buffer(name, None if value is None else value.contiguous())

    @classmethod
    def from_checkpoint(cls, checkpoint, name, config=None):
        from .checkpoint import quant_config
        if config is None:
            config = quant_config(checkpoint, name + '.comfy_quant')
        keys = set(checkpoint.keys())
        def tensor(suffix, required=False):
            key = name + '.' + suffix
            if key not in keys:
                if required:
                    raise ValueError(f'Missing grouped INT8 tensor: {key}')
                return None
            return checkpoint.get_tensor(key)
        return cls(tensor('weight', True), tensor('weight_s_rel', True),
                   tensor('weight_s_channel', True), tensor('bias'),
                   tensor('weight_codebook'), tensor('weight_correction'), config)

    def forward(self, values, *, input_act=None):
        try:
            from comfy_kitchen.tensor.w4a8_int8 import w4a8_int8_linear
        except ImportError as exc:
            raise RuntimeError('H3 W4A8/W6A8 requires Comfy Kitchen with grouped INT8 support (0.2.41 or compatible).') from exc
        if input_act not in (None, 'swiglu'):
            raise ValueError('Unsupported H3 grouped INT8 input activation.')
        width = self.in_features * (2 if input_act == 'swiglu' else 1)
        if values.shape[-1] != width:
            raise ValueError(f'Expected {width} input features.')
        projected = w4a8_int8_linear(
            values.reshape(-1, width).contiguous(), self.weight, self.scale, self.channel,
            codebook=self.codebook, correction=self.correction,
            bias=None if self.bias is None else self.bias.to(values.dtype),
            group_size=self.quant_group_size, convrot_groupsize=self.group_size,
            out_dtype=values.dtype, input_act=input_act,
        )
        return projected.reshape(*values.shape[:-1], self.out_features)
