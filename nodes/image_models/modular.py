"""Z-Image components for the shared loader / text / VAE / KSampler nodes."""
from functools import lru_cache
from math import log as logarithm

from diffusion.values import QwenConditioning, QwenLatent
from studio_log import log


@lru_cache(maxsize=1)
def tokenizer():
    from transformers import AutoTokenizer
    from .builders import ASSETS
    return AutoTokenizer.from_pretrained(ASSETS / "qwen3/tokenizer", local_files_only=True)


def sigmas_for(scheduler, steps, denoise):
    from diffusion.sampling import schedule
    # "turbo" is the legacy Qwen-specific table, not Z-Image's flow schedule.
    scheduler = "simple" if scheduler == "turbo" else scheduler
    return scheduler, schedule(scheduler, steps, denoise, mu=logarithm(3.0))


class ZImageBackend:
    label = "Z-Image"

    @staticmethod
    def matches(checkpoint, keys, kind):
        if kind == "diffusion_model":
            return ("cap_embedder.1.weight" in keys and "x_embedder.weight" in keys
                    and checkpoint.get_slice("cap_embedder.1.weight").get_shape() == [3840, 2560])
        if kind == "text_encoder" and "model.embed_tokens.weight" in keys:
            # Qwen3 and Qwen3-VL 4B share a text width. The latter also stores
            # visual weights and remains on the existing Krea 2 path.
            return (checkpoint.get_slice("model.embed_tokens.weight").get_shape() == [151936, 2560]
                    and not any(key.startswith(("visual.", "model.visual.")) for key in keys))
        if kind == "vae":
            return ("decoder.conv_in.weight" in keys and "encoder.conv_in.weight" in keys
                    and checkpoint.get_slice("decoder.conv_in.weight").get_shape() == [512, 16, 3, 3]
                    and checkpoint.get_slice("encoder.conv_in.weight").get_shape()[1] == 3)
        return False

    @staticmethod
    def begin():
        # A resident all-in-one pipeline may otherwise occupy the same GPU.
        from . import runtime
        if runtime._cached is not None:
            runtime.release()

    @staticmethod
    def encode(runtime, model, prompt, check):
        import torch
        from . import builders

        processor = tokenizer()
        text = processor.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False,
            add_generation_prompt=True, enable_thinking=True)
        tokens = processor.encode(text, add_special_tokens=False)
        if len(tokens) > 4096:
            raise ValueError("The Z-Image prompt exceeds 4096 tokens.")
        log.info("Z-Image · Loading Qwen3 text encoder %s (%d tokens)", model.path.name, len(tokens))
        encoder = runtime.load_component("text_encoder", model,
            lambda device: builders.text_encoder("zimage", str(model.path), check).to(device),
            512 * 2**20, check)
        try:
            ids = torch.tensor([tokens], dtype=torch.long, device=runtime.memory.device)
            output = encoder.model(input_ids=ids, attention_mask=torch.ones_like(ids),
                                   use_cache=False, output_hidden_states=True).hidden_states[-2]
            return output.cpu().contiguous()
        finally:
            del encoder
            runtime.release("text_encoder")

    @staticmethod
    def load_transformer(path, device, check):
        from . import builders
        return builders.transformer("zimage", str(path), check).to(device)

    @staticmethod
    def load_vae(path, device, check, *, encode=False):
        from . import builders
        vae = builders.vae("zimage", str(path), check)
        vae.enable_tiling()
        return vae.to(device)

    @staticmethod
    def validate_conditioning(model, positive, negative, cfg):
        if not isinstance(positive, QwenConditioning) or positive.family != "zimage":
            raise ValueError("Z-Image needs conditioning from the Qwen3 4B text encoder.")
        if cfg != 1 and negative is None:
            raise ValueError("Connect negative conditioning when CFG differs from 1. Use CFG 1 for Z-Image Turbo.")
        if negative is not None and (not isinstance(negative, QwenConditioning)
                                    or negative.family != "zimage" or positive.signature != negative.signature):
            raise ValueError("Encode the positive and negative prompts with the same Qwen3 text encoder.")

    def sample(self, runtime, model, positive, negative, latent, seed, cfg, checkpoint, *,
               steps=8, sampler_name="euler", scheduler="simple", denoise=1):
        import torch
        from diffusion.sampling import step

        scheduler, sigmas = sigmas_for(scheduler, steps, denoise)
        if not sigmas:
            return latent
        self.validate_conditioning(model, positive, negative, cfg)
        if latent.family not in (None, "zimage"):
            raise ValueError("Z-Image needs an empty latent or a latent from its AE VAE.")
        if latent.width % 16 or latent.height % 16:
            raise ValueError("Z-Image dimensions must be multiples of 16.")
        device = runtime.memory.device
        height, width = latent.height // 8, latent.width // 8
        expected = (1, 16, 1, height, width)
        if latent.samples is not None and tuple(latent.samples.shape) != expected:
            raise ValueError("The input latent does not match Z-Image's 16-channel AE format.")
        with runtime.operation(model, checkpoint) as check:
            tokens = height * width // 4
            rows = tokens + max(positive.embeddings.shape[1], negative.embeddings.shape[1] if negative else 0)
            runtime.prepare_transformer(model, max(768 * 2**20, tokens * 192 * 1024), rows, check)
            generator = torch.Generator("cpu").manual_seed(seed)

            def noise():
                return torch.randn(expected, generator=generator, dtype=torch.float32).to(device)

            samples = noise().mul_(sigmas[0])
            if latent.samples is not None:
                samples.add_(latent.samples.to(device=device, dtype=torch.float32), alpha=1 - sigmas[0])
            cond = positive.embeddings[0].to(device=device, dtype=torch.bfloat16)
            uncond = negative.embeddings[0].to(device=device, dtype=torch.bfloat16) if cfg != 1 else None

            def velocity(values, sigma, embedding):
                # Z-Image predicts the negative flow velocity at time 1-sigma.
                time = torch.tensor([1 - sigma], device=device, dtype=torch.float32)
                output = runtime.transformer(list(values.to(torch.bfloat16).unbind(0)), time,
                                             [embedding], return_dict=False)[0]
                return -torch.stack(output).float()

            def predict(values, sigma):
                check()
                direction = velocity(values, sigma, cond)
                if uncond is not None:
                    baseline = velocity(values, sigma, uncond)
                    direction = baseline + cfg * (direction - baseline)
                return direction

            total = len(sigmas) - 1
            log.info("Z-Image · Sampling %d × %d · %s / %s · CFG %g · denoise %g",
                     latent.width, latent.height, sampler_name, scheduler, cfg, denoise)
            for index, (sigma, following) in enumerate(zip(sigmas, sigmas[1:]), 1):
                samples = step(sampler_name, samples, predict(samples, sigma), sigma, following, predict, noise)
                if report := getattr(checkpoint, "report", None):
                    report(index / total)
                log.info("Z-Image · Denoising step %d/%d", index, total)
            return QwenLatent(latent.width, latent.height, samples.contiguous().cpu(), "zimage")

    def encode_image(self, runtime, model, image, checkpoint):
        import numpy as np
        import torch

        width, height = image.width // 16 * 16, image.height // 16 * 16
        if not width or not height:
            raise ValueError("VAE Encode needs an image at least 16 × 16 pixels.")
        with runtime.operation(model, checkpoint) as check:
            vae = runtime.prepare_vae(model, width, height, check, encode=True)
            if image.size != (width, height):
                left, top = (image.width - width) // 2, (image.height - height) // 2
                image = image.crop((left, top, left + width, top + height))
            pixels = torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1).unsqueeze(0)
            pixels = pixels.to(device=runtime.memory.device, dtype=torch.bfloat16).div_(127.5).sub_(1)
            modes = vae.encode(pixels).latent_dist.mode().float()
            samples = (modes - vae.config.shift_factor) * vae.config.scaling_factor
            check()
            return QwenLatent(width, height, samples.unsqueeze(2).contiguous().cpu(), "zimage")

    def decode(self, runtime, model, latent, checkpoint, *, tiled=None):
        import numpy as np
        import torch
        from PIL import Image

        if latent.family not in (None, "zimage"):
            raise ValueError("The AE VAE and latent belong to different model families.")
        with runtime.operation(model, checkpoint) as check:
            vae = runtime.prepare_vae(model, latent.width, latent.height, check)
            values = latent.samples
            if values is None:
                values = torch.zeros(1, 16, 1, latent.height // 8, latent.width // 8)
            if tuple(values.shape) != (1, 16, 1, latent.height // 8, latent.width // 8):
                raise ValueError("The latent does not match the AE VAE's 16-channel format.")
            values = values.squeeze(2).to(device=runtime.memory.device, dtype=torch.bfloat16)
            pixels = runtime.decode_vae(vae, values / vae.config.scaling_factor + vae.config.shift_factor, tiled=tiled)
            array = ((pixels[0].float() + 1) * 127.5).clamp_(0, 255).round_().to(torch.uint8)
            check()
            return Image.fromarray(array.permute(1, 2, 0).contiguous().cpu().numpy())


backend = ZImageBackend()
