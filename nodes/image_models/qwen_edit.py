"""Image-aware Qwen 2.1 conditioning and KSampler integration."""
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
import hashlib

from diffusion.values import QwenConditioning, QwenLatent, component
from diffusion.cache_pressure import guard
from studio_log import log

MAX_IMAGES = 16
GIB = 2 ** 30
MIB = 2 ** 20
_CACHE = OrderedDict()
_CACHE_BYTES = 0


@dataclass(frozen=True)
class EditConditioning(QwenConditioning):
    family: str = "qwen21_edit"
    references: tuple = ()
    image_mask: object = None
    context_signature: str = ""


def aligned_image(image):
    from PIL import Image
    size = tuple(max(32, round(value / 32) * 32) for value in image.size)
    return image.convert("RGBA").resize(size, Image.Resampling.LANCZOS) if image.size != size else image.convert("RGBA")


def context_key(model, vae, images, prompt, negative):
    digest = hashlib.sha256(repr((model.identity, vae.identity if vae else None, prompt, negative)).encode())
    for image in images:
        digest.update(repr(image.size).encode())
        digest.update(image.tobytes())
    return digest.hexdigest()


@lru_cache(maxsize=1)
def processor():
    from .runtime import processor as create
    result = create()
    # Inputs are already aligned to the VAE grid; the vision processor must keep it.
    result.image_processor.size = {"shortest_edge": 32 * 32, "longest_edge": 40_000_000}
    return result


def encode(models, vae, prompt, negative, images, checkpoint):
    global _CACHE_BYTES
    import torch
    from diffusion import qwen_runtime
    from diffusers import QwenImage21Pipeline
    from . import builders

    model = component(models, "text_encoder")
    if model.family != "qwen21":
        raise ValueError("Text Encode Qwen Image 2.1 needs the Qwen3-VL 8B text encoder.")
    vae = component(vae, "vae") if vae is not None else None
    if vae is not None and vae.family != "qwen21":
        raise ValueError("Connect the Qwen Image 2.1 VAE.")
    if len(images) > MAX_IMAGES:
        raise ValueError(f"Connect at most {MAX_IMAGES} reference images.")
    checkpoint()
    images = [aligned_image(image) for image in images if image is not None]
    key = context_key(model, vae, images, prompt, negative)
    if key in _CACHE:
        _CACHE.move_to_end(key)
        log.info("Qwen Edit · Reused positive, negative and reference conditioning")
        return _CACHE[key][0]

    runtime = qwen_runtime()
    backend.begin()
    references = tuple(runtime.encode_image(vae, image, checkpoint) for image in images) if vae else ()
    dimensions = images[0].size if images else (1024, 1024)
    with runtime.operation(model, checkpoint) as check:
        runtime.park_inactive("text_encoder")
        visual_tokens = sum(image.width * image.height // 1024 for image in images)
        workspace = max(GIB, visual_tokens * 256 * 1024)
        encoder = runtime.load_component("text_encoder", model,
            lambda device: builders.text_encoder("qwen21", str(model.path), check).to(device), workspace, check)
        try:
            helper = QwenImage21Pipeline(scheduler=None, vae=None, transformer=None,
                                         text_encoder=encoder, processor=processor())
            results = []
            for label, value in (("positive", prompt), ("negative", negative)):
                check()
                log.info("Qwen Edit · Encoding %s prompt · %d reference image(s)", label, len(images))
                embedding, attention, image_mask = helper._get_qwen_prompt_embeds(
                    prompt=value, image=images or None, device=runtime.memory.device)
                if not references:
                    image_mask = image_mask.new_zeros(image_mask.shape)
                expected = sum(ref.width * ref.height // 1024 for ref in references)
                if int(image_mask.sum()) != expected:
                    raise ValueError("Reference image tokens do not match the VAE grid. Resize the input images before encoding.")
                results.append(EditConditioning(model.identity, embedding.cpu().contiguous(),
                    references=references, image_mask=image_mask.cpu().contiguous(), context_signature=key))
                del embedding, attention, image_mask
            check()
        finally:
            runtime.release("text_encoder")
    output = (*results, QwenLatent(*dimensions, family="qwen21"))
    size = sum(value.embeddings.nbytes + value.image_mask.nbytes for value in results)
    size += sum(ref.samples.nbytes for ref in references)
    if size <= 64 * MIB:
        _CACHE[key] = (output, size)
        _CACHE_BYTES += size
        while _CACHE_BYTES > 64 * MIB:
            _, (_, expired_size) = _CACHE.popitem(last=False)
            _CACHE_BYTES -= expired_size
    return output


def packed_reference(reference, device):
    import torch
    value = reference.samples
    height, width = reference.height // 16, reference.width // 16
    if value is None or tuple(value.shape) not in ((1, 64, 1, height, width), (1, 64, height, width)):
        raise ValueError("A Qwen reference latent has an invalid shape.")
    return value.reshape(1, 64, height * width).transpose(1, 2).to(device=device, dtype=torch.bfloat16)


def predictor(transformer, conditioning, height, width, times, device):
    import torch
    from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21KVCache

    tokens = height * width
    references = conditioning.references
    embeddings = conditioning.embeddings.to(device=device, dtype=torch.bfloat16)
    prefix = [packed_reference(ref, device) for ref in references]
    prefix = torch.cat(prefix, dim=1) if prefix else None
    shapes = [(1, ref.height // 16, ref.width // 16) for ref in references] + [(1, height, width)]
    mask = torch.cat((conditioning.image_mask.to(device), torch.ones(1, tokens // 4, device=device, dtype=torch.bool)), dim=1)
    if mask.shape[1] != embeddings.shape[1] + tokens // 4:
        raise ValueError("The reference conditioning mask does not match the prompt.")
    enabled = transformer.config.causal_condition
    cache = QwenImage21KVCache(len(transformer.transformer_blocks)) if enabled else None
    mode = "extract" if enabled else None

    def predict(values, sigma):
        nonlocal mode
        hidden = values.to(torch.bfloat16)
        if prefix is not None:
            hidden = torch.cat((prefix, hidden), dim=1)
        output = transformer(hidden_states=hidden, encoder_hidden_states=embeddings, timestep=times[sigma],
            img_shapes=[shapes], img_mask=mask, kv_cache=cache, kv_cache_mode=mode, return_dict=False)[0][:, -tokens:].float()
        mode = "cached" if enabled else None
        return output

    return predict


def sampling_workspace(positive, negative, target_tokens):
    # One vision slot expands to FOUR actual transformer/KV tokens.
    # Reserve both the retained prefix cache and the larger first-step activations.
    conditionings = [value for value in (positive, negative) if value is not None]
    prefixes = [value.embeddings.shape[1] + 3 * int(value.image_mask.sum()) for value in conditionings]
    cache = sum(prefixes) * 4096 * 4 * 32  # K + V, BF16, 32 layers
    prefill = target_tokens + max(prefixes, default=0)
    return max(768 * MIB, cache + prefill * 128 * 1024 + 512 * MIB)


class QwenEditBackend:
    label = "Qwen Edit"
    conditioning_backend = True

    @staticmethod
    def matches(checkpoint, keys, kind):
        return False

    @staticmethod
    def begin():
        from . import runtime
        if runtime._cached is not None:
            runtime.release()

    def sample(self, runtime, model, positive, negative, latent, seed, cfg, checkpoint, *,
               steps=8, sampler_name="euler", scheduler="turbo", denoise=1):
        import torch
        from diffusion.sampling import schedule, step
        if model.family != "qwen21":
            raise ValueError("Qwen Image 2.1 conditioning requires a Qwen Image 2.1 diffusion model.")
        if not isinstance(positive, EditConditioning):
            raise ValueError("Connect Positive from Text Encode Qwen Image 2.1.")
        if cfg != 1 and not isinstance(negative, EditConditioning):
            raise ValueError("Connect Negative from Text Encode Qwen Image 2.1 when CFG differs from 1.")
        if negative is not None and (not isinstance(negative, EditConditioning) or
                negative.signature != positive.signature or negative.context_signature != positive.context_signature):
            raise ValueError("Use positive and negative conditioning from the same Qwen Image 2.1 encoder.")
        if latent.family not in (None, "qwen21") or latent.width % 32 or latent.height % 32:
            raise ValueError("Use a Qwen latent whose dimensions are multiples of 32.")
        sigmas = schedule(scheduler, steps, denoise)
        if not sigmas:
            return latent
        height, width = latent.height // 16, latent.width // 16
        expected = (1, 64, 1, height, width)
        if latent.samples is not None and tuple(latent.samples.shape) not in (expected, (1, 64, height, width)):
            raise ValueError("The latent shape does not match its dimensions.")
        with runtime.operation(model, checkpoint) as check:
            tokens = height * width
            ref_tokens = sum(ref.width * ref.height // 256 for ref in positive.references)
            text_tokens = max(positive.embeddings.shape[1], negative.embeddings.shape[1] if negative else 0)
            rows = tokens + ref_tokens + text_tokens
            workspace = sampling_workspace(positive, negative if cfg != 1 else None, tokens)
            runtime.prepare_transformer(model, workspace, rows, check)
            generator = torch.Generator("cpu").manual_seed(seed)
            device = runtime.memory.device

            def packed(values):
                return values.reshape(1, 64, tokens).transpose(1, 2).contiguous().to(device)

            def noise():
                return packed(torch.randn(expected, generator=generator, dtype=torch.float32))

            samples = noise().mul_(sigmas[0])
            if latent.samples is not None:
                samples.add_(packed(latent.samples), alpha=1 - sigmas[0])
            time_values = torch.tensor(sigmas[:-1], dtype=torch.float32, device=device)
            times = {sigma: time_values[index:index + 1] for index, sigma in enumerate(sigmas[:-1])}
            cond = predictor(runtime.transformer, positive, height, width, times, device)
            uncond = predictor(runtime.transformer, negative, height, width, times, device) if cfg != 1 else None

            def predict(values, sigma):
                check()
                result = cond(values, sigma)
                if uncond:
                    baseline = uncond(values, sigma)
                    result = baseline + cfg * (result - baseline)
                return result

            total = len(sigmas) - 1
            log.info("Qwen Edit · Sampling %d × %d · %d reference(s) · %s / %s · denoise %g",
                     latent.width, latent.height, len(positive.references), sampler_name, scheduler, denoise)
            with guard(runtime.transformer, torch):
                for index, (sigma, following) in enumerate(zip(sigmas, sigmas[1:]), 1):
                    samples = step(sampler_name, samples, predict(samples, sigma), sigma, following, predict, noise)
                    check()
                    if report := getattr(checkpoint, "report", None):
                        report(index / total)
                    log.info("Qwen Edit · Denoising step %d/%d", index, total)
            result = samples.transpose(1, 2).reshape(expected).contiguous().cpu()
            return QwenLatent(latent.width, latent.height, result, "qwen21")


backend = QwenEditBackend()


def definition():
    from dataclasses import replace
    from utility_fields import slot, text, utility

    def run(models, *values, checkpoint):
        images, (vae, prompt, negative) = values[:MAX_IMAGES], values[MAX_IMAGES:]
        return encode(models, vae, prompt, negative, images, checkpoint)

    node = utility("Text Encode Qwen Image 2.1", "Conditioning", run, (
        slot("models", "Text Encoder", "text_encoder", accepts=("text_encoder", "diffusion_models")),
        *(slot(f"image_{index}", f"Image {index}", "image", optional=True) for index in range(1, MAX_IMAGES + 1)),
        slot("vae", "VAE", "vae", optional=True, accepts=("vae", "diffusion_models")),
        text("prompt", "Prompt", multiline=True, maximum=20000),
        text("negative", "Negative prompt", multiline=True, maximum=20000),
    ), (("positive", "Positive", "conditioning"), ("negative", "Negative", "conditioning"),
        ("latent", "Latent", "latent")),
        category="Diffusion", icon="T", editor="text", uses_checkpoint=True, volatile=True,
        description="Image-aware Qwen 2.1 conditioning for KSampler. Image inputs grow on connection, up to 16. "
                    "The first image sets the latent size, rounded to multiples of 32. Resize images upstream.")
    return replace(node, dynamic_port_pattern=r"^image_(\d+)$")
