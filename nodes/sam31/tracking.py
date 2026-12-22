"""One forward-only SAM 3.1 multiplex session, initialized from the first frame."""

from collections import deque
import math

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from transformers.models.sam3_tracker.configuration_sam3_tracker import Sam3TrackerMaskDecoderConfig
from transformers.models.sam3_tracker.modeling_sam3_tracker import Sam3TrackerMaskDecoder

from .clicks import _decoder_name, build_vision, make_tracker
from .detector import pixel_values
from .memory import GRID, SLOTS, WIDTH, MemoryReader, SpatialMemory, flatten, rotation_table


def _pointer_head():
    return nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.ReLU(), nn.Linear(WIDTH, WIDTH),
                         nn.ReLU(), nn.Linear(WIDTH, WIDTH))


def _position(matrix):
    axis = (torch.arange(GRID, device=matrix.device, dtype=torch.float32) + .5) / GRID
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    angles = (torch.stack((x, y), -1) * 2 - 1) @ matrix.float()
    angles = angles * math.tau
    return torch.cat((angles.sin(), angles.cos()), -1).movedim(-1, 0)[None].to(matrix.dtype)


def _tokens(decoder, masks, *extra):
    return torch.cat((decoder.obj_score_token.weight, decoder.iou_token.weight, masks, *extra))[None, None]


class _Multiplex(nn.Module):
    def __init__(self):
        super().__init__()
        self.storage = SpatialMemory()
        self.reader = MemoryReader()
        self.interactive_mask_downsample = nn.Conv2d(1, 1, 4, 4)
        self.interactive_obj_ptr_proj = _pointer_head()
        self.obj_ptr_proj = _pointer_head()
        self.obj_ptr_tpos_proj = nn.Linear(WIDTH, WIDTH)
        self.no_obj_ptr_linear = nn.Linear(WIDTH, WIDTH)
        self.register_buffer("output_valid_embed", torch.empty(SLOTS, WIDTH))
        self.register_buffer("output_invalid_embed", torch.empty(SLOTS, WIDTH))
        self.register_buffer("no_obj_embed_spatial", torch.empty(SLOTS, WIDTH))
        self.register_buffer("maskmem_tpos_enc", torch.empty(7, 1, 1, WIDTH))
        self.register_buffer("position_matrix", torch.empty(2, 128))
        # Multiplex has exactly three alternatives per slot, no fourth token.
        config = Sam3TrackerMaskDecoderConfig(num_multimask_outputs=2)
        config._attn_implementation = "sdpa"
        self.mask_decoder = Sam3TrackerMaskDecoder(config)
        self.mask_decoder.iou_prediction_head.sigmoid_output = False
        self.mask_decoder.mask_tokens = nn.Embedding(SLOTS * 3, WIDTH)
        self.mask_decoder.iou_token = nn.Embedding(SLOTS, WIDTH)
        self.mask_decoder.obj_score_token = nn.Embedding(SLOTS, WIDTH)

    def first_pointers(self, trunk, masks):
        # The interactive neck shares the ViT pass with the propagation neck.
        # Pointer tokens require only its final level, no pixel upsampler.
        base = self.initial_neck(trunk)
        base = base + self.no_memory.reshape(1, WIDTH, 1, 1)
        decoder = self.initial_decoder
        sparse = self.initial_prompt.not_a_point_embed.weight.expand(2, -1)
        query = _tokens(decoder, decoder.mask_tokens.weight, sparse)
        pos = _position(self.initial_position)
        pointers = []
        for batch in masks.split(2):
            low = self.interactive_mask_downsample(batch)
            prompt = F.interpolate(low.float(), (GRID * 4, GRID * 4), mode="bilinear",
                                   align_corners=False, antialias=True).to(base.dtype)
            dense = self.initial_prompt.mask_embed(prompt)
            outputs, _ = decoder.transformer(query.expand(len(batch), -1, -1, -1),
                                              base + dense, pos.expand_as(dense), None)
            active = decoder.pred_obj_score_head(outputs[:, 0, 0]) > 0
            vector = self.interactive_obj_ptr_proj(outputs[:, 0, 2])
            pointers.append(torch.where(active, vector, self.no_obj_ptr_linear(vector)))
        return torch.cat(pointers)

    def propagate(self, feature, trunk, pos, number):
        decoder = self.mask_decoder
        valid = torch.cat((self.output_valid_embed[:number], self.output_invalid_embed[number:]))
        queries = decoder.mask_tokens.weight + valid.repeat_interleave(3, dim=0)
        decoded, images = decoder.transformer(_tokens(decoder, queries), feature, pos, None)
        tokens = decoded[0, 0]
        present = decoder.pred_obj_score_head(tokens[:number]) > 0
        scores = decoder.iou_prediction_head(tokens[SLOTS:SLOTS + number])
        choices = tokens[SLOTS * 2:].reshape(SLOTS, 3, WIDTH)[:number]
        index = scores.argmax(1)
        rows = torch.arange(number, device=index.device)
        ptr = self.obj_ptr_proj(choices[rows, index])
        ptr = torch.where(present, ptr, self.no_obj_ptr_linear(ptr))

        # Apply only the best filter per object to the high-resolution map.
        filters = torch.stack([head(choices[:, i]) for i, head in
                               enumerate(decoder.output_hypernetworks_mlps)], dim=1)
        spatial = images[0].transpose(1, 2).reshape_as(feature)
        pyramid = self.vision.neck.fpn_layers
        x = decoder.upscale_conv1(spatial) + decoder.conv_s1(pyramid[1](trunk))
        x = F.gelu(decoder.upscale_layer_norm(x))
        x = F.gelu(decoder.upscale_conv2(x) + decoder.conv_s0(pyramid[0](trunk)))
        logits = (filters[rows, index] @ x[0].flatten(1)).reshape(number, 1, *x.shape[-2:])
        return logits.float().masked_fill(~present[:, :, None, None], -1024.), ptr, present


def make_memory(weights):
    """Load both task heads with one shared vision transformer."""
    state = {}
    for key, tensor in weights.items():
        if not key.startswith("tracker.model."):
            continue
        name = key.removeprefix("tracker.model.")
        if name.startswith(("interactive_sam_", "interactivity_")):
            continue
        if name.startswith("sam_mask_decoder."):
            name = _decoder_name(name.removeprefix("sam_mask_decoder."))
        elif name.startswith(("obj_ptr_proj.", "interactive_obj_ptr_proj.")):
            root, _, index, leaf = name.split(".")
            name = f"{root}.{int(index) * 2}.{leaf}"
        else:
            name = name.replace("transformer.encoder.", "reader.")
            name = name.replace("maskmem_backbone.", "storage.")
            name = name.replace("mask_downsampler.encoder.", "mask_downsampler.")
            name = name.replace("fuser.layers.", "fuser.")
            name = name.replace("image_pe_layer.positional_encoding_gaussian_matrix", "position_matrix")
        state[name] = tensor
    with torch.device("meta"):
        module = _Multiplex()
    module.load_state_dict(state, strict=True, assign=True)
    module.vision = build_vision(weights)
    initial = make_tracker(weights)
    module.initial_neck = initial.vision_encoder.neck.fpn_layers[-1]
    module.initial_decoder = initial.mask_decoder
    module.initial_prompt = initial.prompt_encoder
    module.no_memory = initial.no_memory_embedding
    module.register_buffer("initial_position", initial.shared_image_embedding.positional_embedding)
    return module.eval()


def _prepare_masks(masks, feature):
    masks = masks if isinstance(masks, (list, tuple)) else [masks]
    if not 1 <= len(masks) <= SLOTS:
        raise ValueError(f"SAM 3.1 Video needs 1 to {SLOTS} starting masks.")
    scaled = [np.asarray(mask.convert("L").resize((1008, 1008), Image.Resampling.BILINEAR)) > 127
              for mask in masks]
    if any(not entry.any() for entry in scaled):
        raise ValueError("An initial SAM 3.1 mask is empty at tracking resolution.")
    return torch.from_numpy(np.stack(scaled)).to(feature)[:, None]


class Track:
    """Keep the original prompt, six recent spatial memories and 15 recent pointer sets."""

    def __init__(self, memory, frame_count=None):
        self.model = memory
        self.frame = 0
        self.history = deque(maxlen=6)
        self.pointers = deque(maxlen=min(16, frame_count or 16) - 1)
        self.rope = rotation_table(memory.position_matrix.device)
        self.pos = _position(memory.position_matrix)

    def _read(self, current):
        model = self.model
        # The anchor has its own age convention. Ordinary history positions
        # count backwards from zero on the immediately preceding frame.
        slots = [self.anchor, *self.history]
        ages = [6 - self.frame if self.frame < 7 else 6, *reversed(range(len(self.history)))]
        positions = [self.grid_pos + model.maskmem_tpos_enc[t] for t in ages]
        pointers = torch.cat((self.anchor_ptr, *self.pointers), dim=1)
        times = torch.tensor([self.frame, *range(1, len(self.pointers) + 1)],
                             device=current.device, dtype=torch.float32)
        scale = torch.arange(WIDTH // 2, device=current.device, dtype=torch.float32).floor_divide(2)
        angle = times[:, None] / max(1, self.pointers.maxlen) / (10000 ** (scale / 64))
        projected = model.obj_ptr_tpos_proj(torch.cat((angle.sin(), angle.cos()), -1).to(current.dtype))
        positions.append(projected.repeat_interleave(SLOTS, dim=0)[None])
        previous = F.pad(torch.cat([entry[0] for entry in slots], dim=1), (0, 0, 0, pointers.shape[1]))
        masks = torch.cat([entry[1] for entry in slots] + [pointers], dim=1)
        return model.reader(current, self.grid_pos, previous, masks, torch.cat(positions, dim=1),
                            self.rope, pointers.shape[1])

    @torch.inference_mode()
    def step(self, image, size, mask=None):
        if (self.frame == 0) != (mask is not None):
            raise ValueError("Supply the initial mask only on the first frame of a tracking session.")
        model = self.model
        # Keep only the lowest pyramid level during the memory read. Compute
        # finer levels on demand at the decoder and skip them on frame one.
        trunk = model.vision.backbone(pixel_values(model.vision, image)).last_hidden_state
        trunk = trunk.transpose(1, 2).reshape(1, -1, GRID, GRID)
        neck = model.vision.neck
        current = neck.fpn_layers[-1](trunk)
        if mask is not None:
            self.grid_pos = flatten(neck.position_encoding(current.shape, current.device, torch.float32)).to(current)
            binary = _prepare_masks(mask, current)
            self.number = len(binary)
            ptr = model.first_pointers(trunk, binary)
            if not torch.isfinite(ptr).all():
                raise ValueError("Non-finite SAM 3.1 tracking seed. Try CPU inference.")
            present = torch.ones(self.number, 1, dtype=torch.bool, device=current.device)
            high = binary * 20 - 10
            result = None
        else:
            feature = self._read(current)
            logits, ptr, present = model.propagate(feature, trunk, self.pos, self.number)
            if not (torch.isfinite(logits).all() & torch.isfinite(ptr).all()):
                raise ValueError("Non-finite SAM 3.1 tracking result. Try CPU inference.")
            high = F.interpolate(logits, (1008, 1008), mode="bilinear", align_corners=False)
            # Resize before the union so subpixel boundaries are preserved.
            union = torch.zeros(size[::-1], device=current.device, dtype=torch.bool)
            for logit in logits.split(1):
                full = F.interpolate(logit, size[::-1], mode="bilinear", align_corners=False)
                union.logical_or_(full[0, 0] > 0)
            result = Image.fromarray(union.to(torch.uint8).mul_(255).cpu().numpy())
        encoded = model.storage(current, high, mask is not None, present, model.no_obj_embed_spatial)
        pointers = F.pad(ptr, (0, 0, 0, SLOTS - self.number))[None]
        entry = (flatten(current), encoded)
        if self.frame == 0:
            self.anchor, self.anchor_ptr = entry, pointers
        else:
            self.history.append(entry)
            self.pointers.appendleft(pointers)
        self.frame += 1
        return result
