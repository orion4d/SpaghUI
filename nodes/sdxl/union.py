"""Xinsir ControlNet Union SDXL single-file weights, standard and ProMax."""

from .weights import _assign


def detect(file, keys):
    """Recognize the Union-specific and SDXL-specific shapes without loading tensors."""
    def shape(key):
        return tuple(file.get_slice(key).get_shape()) if key in keys else None

    tasks = shape("task_embedding")
    return (tasks in ((6, 320), (8, 320))
            and shape("control_add_embedding.linear_1.weight") == (1280, tasks[0] * 256)
            and shape("controlnet_cond_embedding.conv_in.weight") == (16, 3, 3, 3)
            and shape("conv_in.weight") == (320, 4, 3, 3)
            and shape("add_embedding.linear_1.weight") == (1280, 2816)
            and shape("mid_block.attentions.0.transformer_blocks.9.attn2.to_k.weight") == (1280, 2048))


def _model(tasks):
    from diffusers import ControlNetUnionModel

    # Both files use the Diffusers state dictionary directly. The publisher's
    # conditioning embedding widths differ from the library defaults.
    return ControlNetUnionModel(
        in_channels=4,
        conditioning_channels=3,
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D", "CrossAttnDownBlock2D"),
        block_out_channels=(320, 640, 1280),
        layers_per_block=2,
        transformer_layers_per_block=(1, 2, 10),
        attention_head_dim=(5, 10, 20),
        cross_attention_dim=2048,
        use_linear_projection=True,
        conditioning_embedding_out_channels=(16, 32, 96, 256),
        addition_embed_type="text_time",
        addition_time_embed_dim=256,
        projection_class_embeddings_input_dim=2816,
        num_control_type=tasks,
    )


def load(path, dtype, check):
    """Read the selected file on CPU, leaving device placement to SpaghUI."""
    import torch
    from safetensors import safe_open

    check()
    with safe_open(path, framework="pt", device="cpu") as source:
        keys = source.keys()
        if not detect(source, set(keys)):
            raise ValueError("Choose an SDXL ControlNet Union or Union ProMax checkpoint from Xinsir.")
        tasks = source.get_slice("task_embedding").get_shape()[0]
        with torch.device("meta"):
            net = _model(tasks)
        state = {}
        for i, key in enumerate(keys):
            if i % 64 == 0:
                check()
            state[key] = source.get_tensor(key)
    return _assign(net, state, dtype, check, "ControlNet Union")
