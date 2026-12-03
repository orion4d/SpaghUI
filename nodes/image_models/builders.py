"""Construct local Diffusers components without downloading model weights."""
import json
from pathlib import Path
import torch
from safetensors import safe_open
from .quant import references, load_module, Ref

ASSETS=Path(__file__).with_name("assets")
QWEN=Path(__file__).resolve().parents[2]/"spaghui_app/diffusion/assets/qwen-image-2.1"


def config(family, component, filename="config.json"):
    root=QWEN if family=="qwen21" else ASSETS/family
    return json.loads((root/component/filename).read_text(encoding="utf-8"))


def transformer(family,path,check):
    from diffusers import Flux2Transformer2DModel,ZImageTransformer2DModel,QwenImage21Transformer2DModel
    from diffusers.loaders.single_file_utils import convert_flux2_transformer_checkpoint_to_diffusers,convert_z_image_transformer_checkpoint_to_diffusers
    with safe_open(path,framework="pt",device="cpu") as weights:
        refs=references(weights)
        if family.startswith("klein"):
            spec=config("klein4","transformer")
            spec.update(num_layers=max(int(key.split(".")[1]) for key in refs if key.startswith("double_blocks."))+1,
                        num_single_layers=max(int(key.split(".")[1]) for key in refs if key.startswith("single_blocks."))+1,
                        num_attention_heads=refs["img_in.weight"].shape[0]//128,
                        joint_attention_dim=refs["txt_in.weight"].shape[1])
            cls=Flux2Transformer2DModel;mapping=convert_flux2_transformer_checkpoint_to_diffusers(refs)
        elif family=="zimage":
            spec=config(family,"transformer");cls=ZImageTransformer2DModel
            mapping=convert_z_image_transformer_checkpoint_to_diffusers(refs)
        elif family=="qwen21":
            spec=config(family,"transformer");cls=QwenImage21Transformer2DModel;mapping=refs
        elif family=="moss":
            from .vendor.moss import MOSSImageTransformer
            spec=config(family,"transformer");cls=MOSSImageTransformer;mapping=refs
            for key in list(mapping):
                if key.startswith("layers.") and key.endswith(".proj.qkv.weight"):
                    for part,ref in zip(("q","k","v"),mapping[key].chunk(3)):
                        mapping[key.replace("qkv",part)]=ref
        else:raise ValueError("Unknown local image model.")
        with torch.device("meta"):model=cls.from_config(spec)
        if family=="qwen21":
            # The Qwen model stores derived rotary tables as ordinary attributes.
            from diffusion import qwen_weights
            with torch.device("cpu"):
                model.pos_embed=type(model.pos_embed)(model.pos_embed.theta,model.pos_embed.axes_dim)
            time_proj=model.time_text_embed.time_proj
            model.time_text_embed.time_proj=type(time_proj)(time_proj.timestep_dim,time_factor=time_proj.time_factor)
            for index,block in enumerate(model.transformer_blocks):
                prefix=f"transformer_blocks.{index}.img_mlp."
                fused=mapping.get(prefix+"gate_up.weight")
                if fused is not None:
                    gate,up=fused.chunk(2)
                    mapping[prefix+"gate_layer.weight"]=gate
                    mapping[prefix+"proj.weight"]=up
        if family=="moss":
            model.rope.bands=model.rope._default_bands(torch.device("cpu"))
        if family=="zimage":
            model.lora_aliases={ref.name.removesuffix(".weight"):name.removesuffix(".weight")
                for name,ref in mapping.items() if name.endswith(".weight") and not ref.op}
        return load_module(model,weights,mapping,check)


def repair_rotary(model):
    for name,module in list(model.named_modules()):
        if hasattr(module,"inv_freq") and module.inv_freq is not None and module.inv_freq.is_meta:
            if hasattr(module,"config"):
                rebuilt=type(module)(config=module.config,device="cpu")
                model.set_submodule(name,rebuilt)
            else:
                dim=module.inv_freq.numel()*2
                rebuilt=type(module)(dim)
                model.set_submodule(name,rebuilt)


def text_encoder(family,path,check):
    from transformers import Qwen3Config,Qwen3ForCausalLM,Qwen3VLConfig,Qwen3VLForConditionalGeneration
    if family in {"klein4","klein9","zimage"}:
        spec=config("klein9" if family=="klein9" else "klein4","text_encoder")
        cls=Qwen3ForCausalLM;cfg=Qwen3Config(**spec)
        mapper=lambda key:key
    elif family=="qwen21":
        cls=Qwen3VLForConditionalGeneration;cfg=Qwen3VLConfig(**config(family,"text_encoder"))
        mapper=lambda key:key.replace("model.language_model.","model.")
    else:
        from transformers import Qwen3_5Config,Qwen3_5Model
        cls=Qwen3_5Model;cfg=Qwen3_5Config(**config("moss","text_encoder"))
        mapper=lambda key:"model."+key
    cfg._attn_implementation="sdpa"
    # Prompt encoding is one forward pass; autoregressive KV caching is unused.
    cfg.use_cache=False
    if hasattr(cfg,"text_config"):cfg.text_config.use_cache=False
    with torch.device("meta"):model=cls(cfg)
    if hasattr(model,"lm_head"):model.lm_head=torch.nn.Identity()
    repair_rotary(model)
    with safe_open(path,framework="pt",device="cpu") as weights:
        refs=references(weights)
        mapping={key:refs[source] for key in model.state_dict() if (source:=mapper(key)) in refs}
        return load_module(model,weights,mapping,check)


def vae(family,path,check):
    from diffusers import AutoencoderKL,AutoencoderKLFlux2,AutoencoderKLQwenImage21
    from diffusers.loaders.single_file_utils import convert_ldm_vae_checkpoint
    from diffusion.qwen_weights import vae_key
    if family=="qwen21":
        spec=config(family,"vae");cls=AutoencoderKLQwenImage21
    else:
        selected="moss" if family=="moss" else "zimage" if family=="zimage" else "klein4"
        spec=config(selected,"vae");cls=AutoencoderKL if family=="zimage" else AutoencoderKLFlux2
    with safe_open(path,framework="pt",device="cpu") as weights:
        refs=references(weights)
        if family=="qwen21":mapping={vae_key(key):value for key,value in refs.items()}
        else:
            if family!="zimage":
                decoder=refs["decoder.conv_in.weight"].shape[0]
                spec["decoder_block_out_channels"]=[96,192,384,384] if decoder==384 else None
            mapping=refs if "decoder.up_blocks.0.resnets.0.conv1.weight" in refs else convert_ldm_vae_checkpoint(dict(refs),spec)
            for key in ("bn.running_mean","bn.running_var","bn.num_batches_tracked"):
                if key in refs:mapping[key]=refs[key]
        spec.pop("force_upcast",None) if family!="zimage" and family!="qwen21" else None
        with torch.device("meta"):model=cls.from_config(spec)
        return load_module(model,weights,mapping,check,dtype=torch.float32 if family=="moss" else torch.bfloat16)
