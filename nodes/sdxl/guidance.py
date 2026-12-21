"""SDXL ControlNet Union conditioning during the regular KSampler pass."""

import numpy as np
from PIL import Image
import torch

from studio_log import log
from . import SDXLBackend


def control_spec(guides):
    first = guides[0].network
    if any(item.network.identity != first.identity for item in guides[1:]):
        raise ValueError("Connect all SDXL guides to the same Load ControlNet node.")
    log.info("SDXL · ControlNet Union · %s · %s", first.path.name,
             ", ".join(f"{g.mode} ×{g.strength:g} [{g.start:g}, {g.end:g}]" for g in guides))
    return first


def control_image(guide, size, device, dtype):
    rgb = guide.pixels().convert("RGB")
    if rgb.size != size:
        resize = Image.Resampling.NEAREST if guide.mode == "segmentation" else Image.Resampling.BILINEAR
        rgb = rgb.resize(size, resize)
    pixels = torch.from_numpy(np.array(rgb)).permute(2, 0, 1).contiguous()
    return pixels.unsqueeze(0).to(device=device, dtype=dtype).div_(255.0)


class UnionGuidance:
    def __init__(self, network, guides, size, steps, check):
        weight = next(network.parameters())
        self.network = network
        self.entries = []
        for guide in guides:
            check()
            mode = SDXLBackend.control_modes[guide.mode]
            if mode >= network.config.num_control_type:
                raise ValueError(f"{guide.mode} is unavailable with this ControlNet.")
            # Keep full step intervals inside the selected window, as in the
            # Diffusers Union pipeline. Both Heun evaluations belong to one step.
            indices = {i for i in range(steps) if i / steps >= guide.start and (i + 1) / steps <= guide.end}
            if not indices:
                raise ValueError(f"No full step in the {guide.mode} control range. Widen Start / End or raise Steps.")
            image = control_image(guide, size, weight.device, weight.dtype)
            self.entries.append((indices, mode, image, guide.strength))
        self.flags = {}

    def residuals(self, step, x, t, conditioning):
        active = [(mode, image, strength) for indices, mode, image, strength in self.entries if step in indices]
        if not active:
            return {}
        modes, images, strengths = zip(*active)
        batch = x.shape[0]
        if modes not in self.flags:
            flags = x.new_zeros((1, self.network.config.num_control_type))
            flags[:, list(modes)] = 1
            self.flags[modes] = flags
        down, mid = self.network(
            x, t, **conditioning,
            controlnet_cond=[image.expand(batch, -1, -1, -1) for image in images],
            control_type=self.flags[modes].expand(batch, -1),
            control_type_idx=list(modes), conditioning_scale=list(strengths), return_dict=False,
        )
        return {"down_block_additional_residuals": down, "mid_block_additional_residual": mid}
