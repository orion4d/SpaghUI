"""MOSS-Image SFT/Base components for the shared loaders and KSampler."""
from functools import lru_cache
from math import log as logarithm

from diffusion.values import QwenConditioning, QwenLatent
from studio_log import log


@lru_cache(maxsize=1)
def tokenizer():
    from transformers import AutoTokenizer
    from .builders import ASSETS
    return AutoTokenizer.from_pretrained(ASSETS / "moss/tokenizer", local_files_only=True)


def pack_latents(values):
    b, c, h, w = values.shape
    return values.reshape(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4).reshape(b, c * 4, h // 2, w // 2)


def unpack_latents(values):
    b, c, h, w = values.shape
    return values.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, h * 2, w * 2)


def sigmas_for(name, steps, denoise):
    if denoise <= 0:
        return "simple" if name == "turbo" else name, ()
    name = "simple" if name == "turbo" else name
    if name != "simple":
        from diffusion.sampling import schedule
        return name, schedule(name, steps, denoise, mu=logarithm(5.0))
    total = steps if denoise > .9999 else int(steps / denoise)
    if total > 10_000:
        raise ValueError("Increase Denoise or reduce Steps. The expanded schedule exceeds 10,000 steps.")
    from .vendor.moss import MOSSImageScheduler
    scheduler = MOSSImageScheduler()
    scheduler.set_timesteps(total, device="cpu")
    values = tuple(float(value) for value in scheduler.sigmas)
    if denoise <= .9999:
        values = values[-(steps + 1):]
    return name, values


class MOSSBackend:
    label = "MOSS-Image"

    @staticmethod
    def matches(checkpoint, keys, kind):
        if kind == "diffusion_model":
            return ("video_embedder.weight" in keys and "text_embedder.proj.weight" in keys
                    and checkpoint.get_slice("video_embedder.weight").get_shape() == [3072, 128])
        if kind == "text_encoder":
            return ("model.language_model.layers.0.linear_attn.in_proj_qkv.weight" in keys
                    and "model.language_model.embed_tokens.weight" in keys
                    and checkpoint.get_slice("model.language_model.embed_tokens.weight").get_shape() == [248320, 4096])
        if kind == "vae":
            return "bn.running_mean" in keys and checkpoint.get_slice("bn.running_mean").get_shape() == [128]
        return False

    @staticmethod
    def begin():
        from . import runtime
        if runtime._cached is not None:
            runtime.release()

    @staticmethod
    def encode(runtime, model, prompt, check):
        import torch
        from . import builders
        processor = tokenizer()
        formatted = processor.apply_chat_template([{"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True, enable_thinking=True)
        inputs = processor(formatted, return_tensors="pt")
        if inputs.input_ids.shape[1] > 4096:
            raise ValueError("The MOSS-Image prompt exceeds 4096 tokens.")
        log.info("MOSS-Image · Loading Qwen3.5 text encoder %s (%d tokens)", model.path.name, inputs.input_ids.shape[1])
        encoder = runtime.load_component("text_encoder", model,
            lambda device: builders.text_encoder("moss", str(model.path), check).to(device), 768 * 2**20, check)
        try:
            output = encoder(**inputs.to(runtime.memory.device), use_cache=False, return_dict=True).last_hidden_state
            return output.cpu().contiguous()
        finally:
            del encoder
            runtime.release("text_encoder")

    @staticmethod
    def load_transformer(path, device, check):
        from . import builders
        return builders.transformer("moss", str(path), check).to(device)

    @staticmethod
    def load_vae(path, device, check, *, encode=False):
        from . import builders
        vae = builders.vae("moss", str(path), check)
        vae.enable_tiling()
        return vae.to(device)

    @staticmethod
    def validate_conditioning(positive, negative, cfg):
        if not isinstance(positive, QwenConditioning) or positive.family != "moss":
            raise ValueError("MOSS-Image needs conditioning from its Qwen3.5 9B text encoder.")
        if cfg != 1 and negative is None:
            raise ValueError("Connect negative conditioning when CFG differs from 1.")
        if negative is not None and (not isinstance(negative, QwenConditioning) or negative.family != "moss"
                                    or positive.signature != negative.signature):
            raise ValueError("Encode both prompts with the same Qwen3.5 text encoder.")

    def sample(self, runtime, model, positive, negative, latent, seed, cfg, checkpoint, *,
               steps=40, sampler_name="euler", scheduler="simple", denoise=1):
        import torch
        from diffusion.sampling import step
        scheduler, sigmas = sigmas_for(scheduler, steps, denoise)
        if not sigmas:
            return latent
        self.validate_conditioning(positive, negative, cfg)
        if latent.family not in (None, "moss", "flux2"):
            raise ValueError("MOSS-Image needs an empty latent or a latent from its FLUX.2 VAE.")
        if latent.width % 16 or latent.height % 16:
            raise ValueError("MOSS-Image dimensions must be multiples of 16.")
        expected = (1, 128, latent.height // 16, latent.width // 16)
        if latent.samples is not None and tuple(latent.samples.shape) != expected:
            raise ValueError("The latent does not match MOSS-Image's 128-channel packed format.")
        device = runtime.memory.device
        with runtime.operation(model, checkpoint) as check:
            tokens = expected[-2] * expected[-1]
            rows = tokens + max(positive.embeddings.shape[1], negative.embeddings.shape[1] if negative else 0)
            runtime.prepare_transformer(model, max(1024 * 2**20, tokens * 256 * 1024), rows, check)
            generator = torch.Generator("cpu").manual_seed(seed)
            def noise():
                return torch.randn(expected, generator=generator, dtype=torch.float32).to(device)
            samples = noise().mul_(sigmas[0])
            if latent.samples is not None:
                samples.add_(latent.samples.to(device=device, dtype=torch.float32), alpha=1 - sigmas[0])
            cond = positive.embeddings.to(device=device, dtype=torch.bfloat16)
            uncond = negative.embeddings.to(device=device, dtype=torch.bfloat16) if cfg != 1 else None
            def predict(values, sigma):
                check()
                time = torch.tensor([sigma * 1000], device=device, dtype=torch.float32)
                direction = runtime.transformer(values, time, cond).sample.float()
                if uncond is not None:
                    baseline = runtime.transformer(values, time, uncond, skip_layers=(22,)).sample.float()
                    direction = baseline + cfg * (direction - baseline)
                return direction
            total = len(sigmas) - 1
            log.info("MOSS-Image · Sampling %d × %d · %s / %s · CFG %g · denoise %g",
                     latent.width, latent.height, sampler_name, scheduler, cfg, denoise)
            for index, (sigma, following) in enumerate(zip(sigmas, sigmas[1:]), 1):
                samples = step(sampler_name, samples, predict(samples, sigma), sigma, following, predict, noise)
                if report := getattr(checkpoint, "report", None):
                    report(index / total)
                if index == 1 or index == total or index % max(1, total // 10) == 0:
                    log.info("MOSS-Image · Denoising step %d/%d", index, total)
            return QwenLatent(latent.width, latent.height, samples.contiguous().cpu(), "moss")

    def encode_image(self, runtime, model, image, checkpoint):
        import numpy as np
        import torch
        width, height = image.width // 16 * 16, image.height // 16 * 16
        if not width or not height:
            raise ValueError("MOSS VAE Encode needs an image at least 16 × 16 pixels.")
        with runtime.operation(model, checkpoint) as check:
            vae = runtime.prepare_vae(model, width, height, check, encode=True)
            left, top = (image.width - width) // 2, (image.height - height) // 2
            pixels = np.array(image.crop((left, top, left + width, top + height)).convert("RGB"))
            pixels = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0).to(device=runtime.memory.device, dtype=torch.float32)
            values = pack_latents(vae.encode(pixels.div_(127.5).sub_(1)).latent_dist.mode().float())
            mean = vae.bn.running_mean.to(values).view(1, -1, 1, 1)
            std = (vae.bn.running_var + vae.config.batch_norm_eps).sqrt().to(values).view(1, -1, 1, 1)
            check()
            return QwenLatent(width, height, ((values - mean) / std).contiguous().cpu(), "moss")

    def decode(self, runtime, model, latent, checkpoint, *, tiled=None):
        import torch
        from PIL import Image
        if latent.family not in (None, "moss", "flux2"):
            raise ValueError("The FLUX.2 VAE and latent belong to different model families.")
        with runtime.operation(model, checkpoint) as check:
            vae = runtime.prepare_vae(model, latent.width, latent.height, check)
            values = latent.samples
            expected = (1, 128, latent.height // 16, latent.width // 16)
            if values is None:
                values = torch.zeros(expected)
            if tuple(values.shape) != expected:
                raise ValueError("The latent does not match the FLUX.2 VAE's packed format.")
            values = values.to(device=runtime.memory.device, dtype=torch.float32)
            std = (vae.bn.running_var + vae.config.batch_norm_eps).sqrt().to(values).view(1, -1, 1, 1)
            mean = vae.bn.running_mean.to(values).view(1, -1, 1, 1)
            pixels = runtime.decode_vae(vae, unpack_latents(values * std + mean), tiled=tiled)
            array = ((pixels[0].float() + 1) * 127.5).clamp_(0, 255).round_().to(torch.uint8)
            check()
            return Image.fromarray(array.permute(1, 2, 0).contiguous().cpu().numpy())


backend = MOSSBackend()
