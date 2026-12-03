"""SeedVR2 image restoration using SpaghUI's diffusion and memory controls."""

from dataclasses import dataclass

from .values import QwenLatent, component


@dataclass(frozen=True)
class SeedVR2Conditioning:
    signature: tuple
    latent: QwenLatent
    positive: bool


def condition(model, latent):
    model = component(model, "diffusion_model")
    if model.family != "seedvr2" or latent.family != "seedvr2" or latent.samples is None:
        raise ValueError("Connect a SeedVR2 diffusion checkpoint and an encoded SeedVR2 latent.")
    return (SeedVR2Conditioning(model.identity, latent, True),
            SeedVR2Conditioning(model.identity, latent, False))


def tile_settings(tile, overlap):
    if tile % 16 or overlap % 16 or overlap >= tile / 2:
        raise ValueError("Tile size and overlap must be multiples of 16, with overlap less than half the tile size.")
    return int(tile), int(overlap)


def encode(vae, image, tile, overlap, checkpoint):
    from .seedvr2_vae import encode_image

    if image.width % 16 or image.height % 16:
        raise ValueError("Pad the image to multiples of 16 with Pre-Process SeedVR2 Input first.")
    model = component(vae, "vae")
    tile, overlap = tile_settings(tile, overlap)
    sample = run_vae(model, tile, checkpoint, True, lambda vae, device, check, report: encode_image(
        vae, image, tile, overlap, device, check, report))
    return QwenLatent(image.width, image.height, sample, "seedvr2")


def decode(vae, latent, tile, overlap, checkpoint):
    from .seedvr2_vae import decode_image

    if latent.family != "seedvr2" or latent.samples is None:
        raise ValueError("Connect a SeedVR2 latent.")
    model = component(vae, "vae")
    tile, overlap = tile_settings(tile, overlap)
    return run_vae(model, tile, checkpoint, False, lambda vae, device, check, report: decode_image(
        vae, latent.samples, tile, overlap, device, check, report))


def run_vae(model, tile, checkpoint, encode, operation):
    from .qwen21 import DEVICE, MIB, runtime
    from .seedvr2_vae import load_vae

    if model.family != "seedvr2":
        raise ValueError("Connect the SeedVR2 EMA VAE.")
    name = "vae_encoder" if encode else "vae"
    with runtime.operation(model, checkpoint) as check:
        workspace = max(384 * MIB, tile * tile * 2048)
        vae = runtime.load_component(name, model,
            lambda device: load_vae(model.path, device, check, encode=encode), workspace, check)
        report = getattr(checkpoint, "report", None) or (lambda _: None)
        return operation(vae, DEVICE, check, report)


def sample(runtime, model, positive, negative, latent, seed, cfg, checkpoint, *, steps, sampler_name, scheduler, denoise):
    from studio_log import log

    from .qwen21 import DEVICE, MIB, torch
    from .sampling import schedule, step
    from .seedvr2_model import WIDTH, load_transformer

    if latent.family != "seedvr2" or latent.samples is None:
        raise ValueError("Connect the SeedVR2 VAE latent to KSampler.")
    if not isinstance(positive, SeedVR2Conditioning) or positive.signature != model.identity or not positive.positive:
        raise ValueError("Connect Positive from Apply SeedVR2 Conditioning for this model.")
    if positive.latent.samples.shape != latent.samples.shape:
        raise ValueError("SeedVR2 conditioning and sampler latent dimensions must match.")
    if cfg != 1 and (not isinstance(negative, SeedVR2Conditioning) or negative.signature != model.identity
                     or negative.positive or negative.latent is not positive.latent):
        raise ValueError("Connect Negative from the same SeedVR2 Conditioning node when CFG differs from 1.")
    if model.loras:
        raise ValueError("This SeedVR2 sampler expects the original diffusion checkpoint.")
    if scheduler == "turbo":
        scheduler = "simple"
    sigmas = schedule(scheduler, steps, denoise, mu=0)
    if not sigmas:
        return latent

    with runtime.operation(model, checkpoint) as check:
        runtime.release_loras()
        tokens = latent.height * latent.width // 256
        workspace = 512 * MIB + 2 * WIDTH * tokens + 2 * latent.height * latent.width
        if runtime.transformer is None:
            log.info("SeedVR2 · Loading %s", model.path.name)
        runtime.load_component("transformer", model,
            lambda device: load_transformer(model.path, device, check), workspace, check)
        reference = positive.latent.samples[:, :, 0].to(device=DEVICE, dtype=torch.bfloat16)
        start = latent.samples[:, :, 0]
        random = torch.Generator(device="cpu").manual_seed(seed)
        report = getattr(checkpoint, "report", None) or (lambda _: None)

        def noise():
            return torch.randn(start.shape, generator=random, dtype=torch.float32).to(DEVICE)

        values = noise().mul_(sigmas[0])
        if sigmas[0] != 1:
            values.add_(start.to(DEVICE), alpha=1 - sigmas[0])
        total = len(sigmas) - 1
        log.info("SeedVR2 · Sampling %d × %d · %s / %s · %d step(s)", latent.width, latent.height,
                 sampler_name, scheduler, total)
        for index, (sigma, following) in enumerate(zip(sigmas, sigmas[1:])):
            evaluations = 2 if sampler_name == "heun" and following else 1
            branches = 1 if cfg == 1 else 2
            finished = 0

            def predict(state, timestep):
                nonlocal finished

                def branch(is_positive):
                    nonlocal finished
                    direction = runtime.transformer(
                        state.to(torch.bfloat16), reference, timestep, is_positive, check,
                        lambda fraction: report((index + (finished + fraction) / (evaluations * branches)) / total),
                    ).float()
                    finished += 1
                    return direction

                output = branch(True)
                if cfg != 1:
                    baseline = branch(False)
                    output = baseline + cfg * (output - baseline)
                return output

            velocity = predict(values, sigma)
            values = step(sampler_name, values, velocity, sigma, following, predict, noise)
        return QwenLatent(latent.width, latent.height, values.cpu().unsqueeze(2), "seedvr2")
