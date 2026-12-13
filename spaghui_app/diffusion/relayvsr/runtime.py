"""One resident network at a time. Input and output of the graph stay on the host."""

from dataclasses import replace

import numpy as np
import torch
from studio_log import log
from torch.nn import functional as F

from ..sampling import step
from ..wan22.run import MIB, stage
from . import RelayCondition, RelayLatent, keyframes


CHUNK_TOKENS = 16384


def pixels(latent, index, device):
    a = np.array(latent.source.image(index), copy=True)
    t = torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32)
    t.div_(127.5).sub_(1)
    h, w = latent.shape[-2:]
    stride = 16 // latent.scale
    return F.pad(t, (0, w * stride - a.shape[1], 0, h * stride - a.shape[0]), mode="replicate")


def sample(
    runtime,
    model,
    positive,
    negative,
    latent,
    seed,
    cfg,
    checkpoint,
    *,
    steps,
    sampler_name,
    scheduler,
    denoise,
):
    if (steps, sampler_name, scheduler, cfg, denoise) != (1, "euler", "simple", 1, 1):
        raise ValueError("RelayVSR needs 1 step, Euler, Simple, CFG 1, Denoise 1.")
    if (
        not isinstance(latent, RelayLatent)
        or not isinstance(positive, RelayCondition)
        or latent.samples is not None
    ):
        raise ValueError("Connect both outputs from RelayVSR Conditioning.")
    if (
        positive.source is not latent.source
        or model.identity != positive.signature
        or model.identity != latent.signature
        or model.loras
    ):
        raise ValueError("Use the same unmodified RelayVSR model and source for both inputs.")
    _, _, count, h, w = latent.shape
    tokens = h * w // 4
    device = runtime.memory.device
    # Reserve activations separately from the model budget. KV history is on the CPU.
    chunk = min(count, max(1, CHUNK_TOKENS // tokens))
    workspace = 768 * MIB + tokens * (chunk * 150 + 80) * 1024
    state = {}
    with runtime.operation(model, checkpoint) as check:
        with stage(runtime, model, "relay" + str(latent.scale), workspace, check) as net:
            # One CPU draw makes the noise independent of the keyframe chunk size.
            samples = torch.randn(
                latent.shape, device="cpu", generator=torch.Generator(device="cpu").manual_seed(seed)
            )
            for start in range(0, count, chunk):
                check()
                stop = min(count, start + chunk)
                log.info(
                    "RelayVSR x%d · Euler · keyframes %d–%d/%d · %d source frames",
                    latent.scale,
                    start + 1,
                    stop,
                    count,
                    latent.source.count,
                )
                rgb = torch.cat([pixels(latent, i, device) for i in latent.indices[start:stop]])
                noise = samples[:, :, start:stop].to(device).contiguous()
                velocity = net(noise, rgb, start, state, stop < count, check, positive.embeddings)
                result = step("euler", noise, velocity, 1.0, 0.0, None, None)
                if not torch.isfinite(result).all():
                    raise ValueError("Invalid RelayVSR latent. Check INT8 model and Kitchen installation.")
                samples[:, :, start:stop].copy_(result)
                del noise, velocity, rgb, result
    return replace(latent, samples=samples)


def decode_frames(runtime, spec, latent, detail, checkpoint, write):
    if tuple(latent.samples.shape) != latent.shape or latent.indices != keyframes(latent.source.count):
        raise ValueError("RelayVSR latent and source sequence do not match.")
    h, w = latent.shape[-2:]
    workspace = 512 * MIB + h * w * 64000
    with runtime.operation(spec, checkpoint) as check:
        with stage(runtime, spec, "flash" + str(latent.scale), workspace, check) as net:

            def frame(index):
                return pixels(latent, index, runtime.memory.device)

            for i, image in enumerate(net.frames(latent.samples, latent.indices, frame, detail, check), 1):
                check()
                rgb = image[0, :, : latent.height, : latent.width].permute(1, 2, 0).float()
                if not torch.isfinite(rgb).all():
                    raise ValueError(f"Invalid Flash result at frame {i}.")
                write(rgb.clamp(-1, 1).add_(1).mul_(127.5).round_().byte().cpu().numpy())
                if i == 1 or i % 15 == 0 or i == latent.source.count:
                    log.info(
                        "RelayVSR Flash x%d · %d/%d · %d × %d",
                        latent.scale,
                        i,
                        latent.source.count,
                        latent.width,
                        latent.height,
                    )
