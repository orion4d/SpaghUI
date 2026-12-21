"""SAM 3.1 detector and shared vision trunk for the Multiplex checkpoint."""

import re

import numpy as np
from PIL import Image


def _projection(state, name, tensor):
    """Split packed attention weights into views, without duplicating checkpoint storage."""
    packed = re.fullmatch(r"(.+)\.(?:qkv\.|in_proj_)(weight|bias)", name)
    if packed:
        layer, part = packed.groups()
        for letter, view in zip("qkv", tensor.chunk(3, dim=0), strict=True):
            state[f"{layer}.{letter}_proj.{part}"] = view
    else:
        state[name] = tensor


def vision_weights(weights, neck="convs"):
    """Select the detector, interactive or propagation pyramid sharing the ViT."""
    state = {}
    prefix = "detector.backbone.vision_backbone."
    for key, tensor in weights.items():
        if not key.startswith(prefix):
            continue
        name = key[len(prefix):]
        if name.startswith("trunk."):
            name = "backbone." + name[len("trunk."):]
            if name == "backbone.pos_embed":
                # Drop the pretraining class token. The remaining grid tiles to 72 x 72.
                state["backbone.embeddings.position_embeddings"] = tensor[:, 1:]
                continue
            name = name.replace(".patch_embed.proj.", ".embeddings.patch_embeddings.projection.")
            name = name.replace(".blocks.", ".layers.").replace(".ln_pre.", ".layer_norm.")
            name = name.replace(".norm", ".layer_norm").replace(".attn.", ".attention.")
            _projection(state, name.replace(".attention.proj.", ".attention.o_proj."), tensor)
        elif name.startswith(neck + "."):
            _, level, operation, part = name.split(".")
            dest = {
                "dconv_2x2_0": "scale_layers.0", "dconv_2x2_1": "scale_layers.2",
                "dconv_2x2": "scale_layers.0", "conv_1x1": "proj1", "conv_3x3": "proj2",
            }[operation]
            state[f"neck.fpn_layers.{level}.{dest}.{part}"] = tensor
    return state


def restore_rotary(model):
    """Create non-persistent ViT buffers after allocation on the meta device."""
    from transformers.models.sam3.modeling_sam3 import Sam3ViTRotaryEmbedding
    from transformers.models.sam3.configuration_sam3 import Sam3ViTConfig

    config = Sam3ViTConfig()
    for module in model.modules():
        if isinstance(module, Sam3ViTRotaryEmbedding) and module.rope_embeddings_cos.is_meta:
            layer = Sam3ViTRotaryEmbedding(config, module.end_x, module.end_y, module.scale)
            module.rope_embeddings_cos = layer.rope_embeddings_cos
            module.rope_embeddings_sin = layer.rope_embeddings_sin


def _language(name):
    if name.startswith("resizer."):
        return "text_projection." + name.split(".")[-1]
    name = name.removeprefix("encoder.")
    name = name.replace("positional_embedding", "embeddings.position_embedding.weight")
    name = name.replace("token_embedding.", "embeddings.token_embedding.")
    name = name.replace("ln_final.", "final_layer_norm.")
    name = name.replace("transformer.resblocks.", "encoder.layers.")
    name = name.replace(".ln_", ".layer_norm").replace(".attn.", ".self_attn.")
    name = name.replace(".c_fc.", ".fc1.").replace(".c_proj.", ".fc2.")
    return "text_encoder.text_model." + name


def _head(name):
    name = name.replace(".out_proj.", ".o_proj.")
    name = name.replace(".linear1.", ".mlp.fc1.").replace(".linear2.", ".mlp.fc2.")
    if name.startswith("transformer.decoder."):
        name = name.replace("transformer.decoder.", "detr_decoder.")
        name = name.replace(".norm1.", ".vision_cross_attn_layer_norm.")
        name = name.replace(".norm2.", ".self_attn_layer_norm.")
        name = name.replace(".norm3.", ".mlp_layer_norm.")
        name = name.replace(".catext_norm.", ".text_cross_attn_layer_norm.")
        name = name.replace(".ca_text.", ".text_cross_attn.")
        name = name.replace(".cross_attn.", ".vision_cross_attn.")
        name = name.replace(".norm.", ".output_layer_norm.")
        name = name.replace(".bbox_embed.", ".box_head.")
        name = name.replace(".presence_token_head.", ".presence_head.")
        name = name.replace(".presence_token_out_norm.", ".presence_layer_norm.")
        name = name.replace(".boxRPB_embed_", ".box_rpb_embed_")
    elif name.startswith(("geometry_encoder.", "transformer.encoder.")):
        name = name.replace("transformer.encoder.", "detr_encoder.")
        name = name.replace(".encode.", ".layers.").replace(".cross_attn_image.", ".cross_attn.")
        name = re.sub(r"\.norm([123])\.", r".layer_norm\1.", name)
        name = name.replace(".img_pre_norm.", ".vision_layer_norm.")
        name = name.replace(".norm.", ".prompt_layer_norm.").replace(".encode_norm.", ".output_layer_norm.")
        return name
    elif name.startswith("segmentation_head."):
        name = name.replace("segmentation_head.", "mask_decoder.")
        name = name.replace(".mask_predictor.mask_embed.", ".mask_embedder.")
        name = name.replace(".cross_attend_prompt.", ".prompt_cross_attn.")
        name = name.replace(".cross_attn_norm.", ".prompt_cross_attn_norm.")
        name = name.replace(".instance_seg_head.", ".instance_projection.")
        return name.replace(".semantic_seg_head.", ".semantic_projection.")
    elif name.startswith("dot_prod_scoring."):
        name = name.replace("dot_prod_scoring.", "dot_product_scoring.")
        name = name.replace(".prompt_mlp.out_norm.", ".text_mlp_out_norm.")
        name = name.replace(".prompt_mlp.", ".text_mlp.")
        name = name.replace(".hs_proj.", ".query_proj.").replace(".prompt_proj.", ".text_proj.")
    return re.sub(r"(?<!detr_decoder)\.layers\.([012])\.", lambda m: f".layer{int(m[1])+1}.", name)


def make_detector(weights):
    """Load only the modules used by text prompting. No online model lookup."""
    import torch
    from transformers import Sam3Config, Sam3Model

    with torch.device("meta"):
        model = Sam3Model(Sam3Config(vision_config={"scale_factors": [4., 2., 1.]}))
    # Only contextual token representations are used, not CLIP's pooled projection.
    model.text_encoder.text_projection = torch.nn.Identity()
    state = {"vision_encoder." + k: v for k, v in vision_weights(weights).items()}
    for key, tensor in weights.items():
        if not key.startswith("detector."):
            continue
        name = key[len("detector."):]
        if name.startswith(("backbone.vision_backbone.", "geometry_encoder.points_")):
            continue
        if name.startswith("backbone.language_backbone."):
            dest = _language(name[len("backbone.language_backbone."):])
        else:
            dest = _head(name)
        _projection(state, dest, tensor)
    model.load_state_dict(state, strict=True, assign=True)
    restore_rotary(model)
    embeddings = model.text_encoder.text_model.embeddings
    embeddings.position_ids = torch.arange(embeddings.position_ids.shape[-1]).unsqueeze(0)
    return model.eval()


def pixel_values(model, image):
    import torch

    device = model.device
    image_in = image.convert("RGB").resize((1008, 1008), Image.Resampling.BILINEAR)
    rgb = torch.from_numpy(np.array(image_in)).permute(2, 0, 1).unsqueeze(0)
    return rgb.to(device=device, dtype=torch.float32).div_(127.5).sub_(1).to(model.dtype)


def _geometry(model, vision):
    # SAM 3.1 conditions the detector on one image-dependent geometry token
    # even with text alone. Transformers adds it only when boxes are supplied.
    geo = model.geometry_encoder
    values = vision.fpn_hidden_states[-1].flatten(2).transpose(1, 2)
    positions = vision.fpn_position_encoding[-1].flatten(2).transpose(1, 2)
    cls = geo.prompt_layer_norm(geo.final_proj(geo.cls_embed.weight.unsqueeze(0)))
    for layer in geo.layers:
        cls = layer(cls, values, positions, prompt_mask=None)
    return geo.output_layer_norm(cls)


def _predict(model, vision, geometry, tokens, mask):
    import torch

    text = model.get_text_features(input_ids=tokens, attention_mask=mask)
    text.pooler_output = torch.cat((text.pooler_output, geometry), dim=1)
    attention_mask = torch.nn.functional.pad(mask, (0, 1), value=1)
    return model(vision_embeds=vision, text_embeds=text, attention_mask=attention_mask)


def detect(model, image, prompts, threshold, check):
    """Encode the image once, then decode one tokenized concept at a time."""
    import torch

    device = model.device
    check()
    found = {}
    remaining = (512 * 1024**2) // (image.width * image.height)
    with torch.inference_mode():
        vision = model.get_vision_features(pixel_values(model, image))
        check()
        geometry = _geometry(model, vision)
        # Sam3Model drops its last pyramid level. Append the unused slot only
        # once, since every text prompt reads the same three feature maps.
        vision.fpn_hidden_states += (None,)
        vision.fpn_position_encoding += (None,)
        for phrase, (tokens, mask) in prompts.items():
            check()
            output = _predict(model, vision, geometry, tokens.to(device), mask.to(device))
            check()
            found[phrase] = _masks(output, image.size, threshold, remaining, check)
            remaining -= len(found[phrase])
            del output
    return found


def _masks(output, size, threshold, remaining, check):
    import torch

    # Sigmoid would turn an infinite logit into an apparently valid 0 or 1.
    # Check every raw mask via its extrema without a second full mask tensor.
    logits = output.pred_logits[0].float()
    presence = output.presence_logits[0].float()
    masks = output.pred_masks[0]
    valid = logits.isfinite().all() & presence.isfinite().all()
    if masks.numel():
        low, high = torch.aminmax(masks)
        valid = valid & low.isfinite() & high.isfinite()
    if not valid:
        raise ValueError("Non-finite SAM 3.1 detection or mask scores. Try CPU inference.")
    scores = logits.sigmoid() * presence.sigmoid()
    selected = [(s, i) for i, s in enumerate(scores.tolist()) if s > threshold]
    if len(selected) > remaining:
        raise ValueError("SAM 3.1 masks would exceed 512 MiB. Increase Confidence or reduce the image size.")
    results = []
    # Upscale one detection at a time to avoid an objects x canvas allocation on GPU.
    for score, index in sorted(selected, reverse=True):
        check()
        prob = masks[index].float().sigmoid()
        full = torch.nn.functional.interpolate(
            prob[None, None], size=size[::-1], mode="bilinear", align_corners=False,
        )
        binary = (full[0, 0] > 0.5).to(torch.uint8).mul_(255).cpu().numpy()
        del full
        if binary.any():
            results.append((score, Image.fromarray(binary)))
    return results
