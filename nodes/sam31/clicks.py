"""SAM 3.1 point and rectangle selection, independent of the text detector."""

from PIL import Image

from .detector import pixel_values, restore_rotary, vision_weights


def build_vision(weights, neck="propagation_convs"):
    """Build the three-scale pyramid used for video propagation."""
    import torch
    from transformers import Sam3VisionConfig, Sam3VisionModel

    with torch.device("meta"):
        model = Sam3VisionModel(Sam3VisionConfig(scale_factors=[4., 2., 1.]))
    model.load_state_dict(vision_weights(weights, neck=neck), strict=True, assign=True)
    restore_rotary(model)
    return model.eval()


def _decoder_name(key):
    layer, part = key.rsplit(".", 1)
    if layer.startswith("output_upscaling."):
        layer = {"0": "upscale_conv1", "1": "upscale_layer_norm", "3": "upscale_conv2"}[layer.split(".")[1]]
    elif layer.startswith("transformer."):
        layer = layer.replace(".norm", ".layer_norm").replace(".out_proj", ".o_proj")
        layer = layer.replace(".mlp.lin1", ".mlp.proj_in").replace(".mlp.lin2", ".mlp.proj_out")
    elif ".layers." in layer:
        name, index = layer.rsplit(".layers.", 1)
        layer = name + "." + {"0": "proj_in", "1": "layers.0", "2": "proj_out"}[index]
    return "mask_decoder." + layer + "." + part


def _interactive_weights(weights):
    import torch

    # These three FPN levels use the interactive head, distinct from the tracker.
    vision = vision_weights(weights, neck="interactive_convs")
    state = {"vision_encoder." + key: tensor for key, tensor in vision.items()}
    state["no_memory_embedding"] = weights["tracker.model.interactivity_no_mem_embed"]
    prompt = "tracker.model.interactive_sam_prompt_encoder."
    decoder = "tracker.model.interactive_sam_mask_decoder."
    # The prompt and dense positional grids share the same random basis.
    pe = weights[prompt + "pe_layer.positional_encoding_gaussian_matrix"]
    state["shared_image_embedding.positional_embedding"] = pe
    state["prompt_encoder.shared_embedding.positional_embedding"] = pe
    state["prompt_encoder.point_embed.weight"] = torch.cat(
        [weights[prompt + f"point_embeddings.{index}.weight"] for index in range(4)]
    )
    for name in ("no_mask_embed.weight", "not_a_point_embed.weight"):
        state["prompt_encoder." + name] = weights[prompt + name]
    for index, name in ((0, "conv1"), (1, "layer_norm1"), (3, "conv2"), (4, "layer_norm2"), (6, "conv3")):
        for part in ("weight", "bias"):
            state[f"prompt_encoder.mask_embed.{name}.{part}"] = weights[prompt + f"mask_downscaling.{index}.{part}"]
    for key, value in weights.items():
        if key.startswith(decoder):
            state[_decoder_name(key[len(decoder):])] = value
    return state


def make_tracker(weights):
    import torch
    from transformers import Sam3TrackerConfig, Sam3TrackerModel

    with torch.device("meta"):
        config = Sam3TrackerConfig(vision_config={"scale_factors": [4., 2., 1.]})
        model = Sam3TrackerModel(config)
    model.load_state_dict(_interactive_weights(weights), strict=True, assign=True)
    restore_rotary(model)
    return model.eval()


def encode(model, image):
    """Reuse these projected features across edits of the same image."""
    return model.get_image_embeddings(pixel_values(model, image))


def predict(model, features, size, points, box, *, refine=False):
    import torch
    from torch.nn import functional as F

    if not points and not box:
        raise ValueError("Select an object with a point or rectangle.")
    device = features[-1].device
    args = {}
    if points:
        coords = [[x, y] for x, y, _ in points]
        args["input_points"] = torch.tensor([[coords]], dtype=torch.float32, device=device) * 1008
        args["input_labels"] = torch.tensor([[[p[2] for p in points]]], dtype=torch.long, device=device)
    if box:
        args["input_boxes"] = torch.tensor([[box]], dtype=torch.float32, device=device) * 1008
    prior = None
    for _ in range(2 if refine else 1):
        # A single click is ambiguous. Reuse its highest-scoring low-resolution
        # logits as a dense prompt for the optional second decoder pass.
        multi = prior is None and len(points) == 1 and not box
        result = model(image_embeddings=features, multimask_output=multi, input_masks=prior, **args)
        valid = (result.object_score_logits.isfinite().all() & result.iou_scores.isfinite().all()
                 & result.pred_masks.isfinite().all())
        if not valid:
            raise ValueError("Non-finite SAM 3.1 mask prediction. Try CPU inference.")
        if result.object_score_logits.item() <= 0:
            return 0., Image.new("L", size)
        scores = result.iou_scores[0, 0]
        index = scores.argmax()
        logits = result.pred_masks[0, 0, index][None, None]
        if refine and prior is None:
            prior = logits.clamp(-32, 32)
    mask = F.interpolate(logits.float(), size=size[::-1], mode="bilinear", align_corners=False)
    pixels = mask[0, 0].gt(0).to(torch.uint8).mul_(255).cpu().numpy()
    return scores[index].item(), Image.fromarray(pixels)
