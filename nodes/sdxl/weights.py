"""SDXL Base 1.0 components from a local safetensors file.

Build the networks on meta and attach the selected CPU tensors directly. A
combined checkpoint can thus supply one component at a time without loading
the other networks, or requiring a Hub cache or external configuration files.
"""


def _unet():
    from diffusers import UNet2DConditionModel

    return UNet2DConditionModel(
        sample_size=128,
        in_channels=4,
        out_channels=4,
        block_out_channels=(320, 640, 1280),
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D", "CrossAttnDownBlock2D"),
        up_block_types=("CrossAttnUpBlock2D", "CrossAttnUpBlock2D", "UpBlock2D"),
        layers_per_block=2,
        transformer_layers_per_block=(1, 2, 10),
        attention_head_dim=(5, 10, 20),
        cross_attention_dim=2048,
        use_linear_projection=True,
        addition_embed_type="text_time",
        addition_time_embed_dim=256,
        projection_class_embeddings_input_dim=2816,
    )


def _vae():
    from diffusers import AutoencoderKL

    return AutoencoderKL(
        sample_size=1024,
        in_channels=3,
        out_channels=3,
        block_out_channels=(128, 256, 512, 512),
        down_block_types=("DownEncoderBlock2D",) * 4,
        up_block_types=("UpDecoderBlock2D",) * 4,
        layers_per_block=2,
        latent_channels=4,
        scaling_factor=0.13025,
        force_upcast=True,
    )


def _component(path, prefixes, check):
    from safetensors import safe_open

    weights = {}
    check()
    with safe_open(path, framework="pt", device="cpu") as source:
        for key in source.keys():
            if key.startswith(prefixes):
                if len(weights) % 64 == 0:
                    check()
                weights[key] = source.get_tensor(key)
    return weights


def _assign(model, state, dtype, check, label):
    import torch

    # Check the whole mapping before allocating memory for any dtype conversion.
    expected = model.state_dict()
    for key, target in expected.items():
        value = state.get(key)
        if value is None:
            raise ValueError(f"SDXL {label} · missing weight {key}.")
        if value.shape != target.shape:
            raise ValueError(f"SDXL {label} · {key} has shape {tuple(value.shape)}, expected {tuple(target.shape)}.")
        if value.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError(f"SDXL {label} · unsupported {value.dtype} weights at {key}.")
    extra = state.keys() - expected.keys()
    if extra:
        raise ValueError(f"SDXL {label} · unexpected weight {min(extra)}.")
    for i, key in enumerate(state):
        if i % 16 == 0:
            check()
        state[key] = state[key].to(dtype=dtype)
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval().requires_grad_(False)


def load_unet(path, dtype, check):
    """Load the four-channel, epsilon-prediction SDXL Base UNet."""
    import torch
    from diffusers.loaders.single_file_utils import convert_ldm_unet_checkpoint

    weights = _component(path, "model.diffusion_model.", check)
    if not weights:
        raise ValueError("Choose an SDXL Base checkpoint containing the UNet.")
    with torch.device("meta"):
        model = _unet()
    try:
        # SDXL's UNet conversion only renames keys. Route the checkpoint names
        # through it once so SGM LoRAs use exactly the same mapping as the UNet.
        mapping = convert_ldm_unet_checkpoint({key: key for key in weights}, model.config)
    except KeyError as exc:
        raise ValueError(f"SDXL UNet · missing weight {exc}.") from exc
    linear = {f"{name}.weight" for name, layer in model.named_modules() if isinstance(layer, torch.nn.Linear)}
    # The shared LoRA planner handles Comfy prefixes and flattened Kohya keys.
    model.lora_aliases = {
        source.removeprefix("model.diffusion_model.").removesuffix(".weight"): target.removesuffix(".weight")
        for target, source in mapping.items() if source and target in linear
    }
    state = {target: weights.get(source) for target, source in mapping.items()}
    del weights
    return _assign(model, state, dtype, check, "UNet")


def load_vae(path, dtype, check):
    """Load a baked-in VAE or a standalone LDM/Diffusers SDXL VAE."""
    import torch
    from diffusers.loaders.single_file_utils import convert_ldm_vae_checkpoint

    prefixes = ("first_stage_model.", "vae.", "encoder.", "decoder.", "quant_conv.", "post_quant_conv.")
    weights = _component(path, prefixes, check)
    if not weights:
        raise ValueError("No VAE found. Choose an SDXL checkpoint with a VAE or a separate SDXL VAE.")
    with torch.device("meta"):
        model = _vae()
    for prefix in ("first_stage_model.", "vae."):
        if prefix + "encoder.conv_in.weight" in weights:
            weights = {k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)}
            break
    if "encoder.conv_norm_out.weight" in weights:
        state = weights
    else:
        # Diffusers converts old 1x1 projections to linear weights by taking
        # the first spatial element. Reject larger kernels before this step.
        for key, value in weights.items():
            if ".mid.attn_1." in key and value.ndim > 2 and any(d != 1 for d in value.shape[2:]):
                raise ValueError(f"SDXL VAE · expected a 1x1 projection at {key}.")
        try:
            state = convert_ldm_vae_checkpoint(weights, model.config)
        except KeyError as exc:
            raise ValueError(f"SDXL VAE · missing weight {exc}.") from exc
    del weights
    return _assign(model, state, dtype, check, "VAE")
