"""Native Qwen Image 2.1 runtime."""

import gc
from collections import OrderedDict
from contextlib import contextmanager

import numpy as np
import psutil
from PIL import Image
from studio_log import log

from . import krea2_weights as krea2
from . import qwen_weights as weights
from .dynamic_vram import DynamicVRAM
from .cache_pressure import guard
from .extensions import get_backend
from .lora import mount_loras, plan_loras
from .sampling import TURBO as SIGMAS, schedule, step
from .values import QwenConditioning, QwenLatent, component


torch = weights.torch
GIB = 2 ** 30
MIB = 2 ** 20
DEVICE = "cuda:0"
SYSTEM = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"
USER_TURN = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"


class QwenRuntime:
    def __init__(self):
        self.models = None
        self.transformer = None
        self.lora_adapters = ()
        self.lora_hooks = []
        self.lora_scratch = 0
        self.vae = None
        self.vae_encoder = None
        self.resident = {}
        self.memory_modes = {}
        self.managed_components = set()
        self.text_encoder = None
        self.memory = DynamicVRAM(DEVICE, self.available_vram)
        self.tokenizer = None
        self.prompts = OrderedDict()
        self.prompt_bytes = 0
        self.process = psutil.Process()

    def use(self, model):
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise ValueError("Local diffusion needs a CUDA device with BF16 support.")
        names = {"diffusion_model": ("transformer",), "vae": ("vae", "vae_encoder")}.get(model.kind, ())
        if any(name in self.resident and self.resident[name] != model.identity for name in names):
            self.release(*names)
        self.models = model

    def release(self, *names):
        loaded = any(getattr(self, name) is not None for name in names)
        if "transformer" in names:
            self.release_loras()
        for name in names:
            self.memory.remove(name)
            setattr(self, name, None)
            self.resident.pop(name, None)
            self.memory_modes.pop(name, None)
            self.managed_components.discard(name)
        if loaded:
            torch.cuda.empty_cache()

    def release_loras(self):
        if not self.lora_hooks and not self.lora_adapters:
            return
        self.memory.remove("transformer")
        for hook in self.lora_hooks:
            hook.remove()
        if self.transformer is not None:
            for module in tuple(self.transformer.modules()):
                if "_spagh_lora" in module._modules:
                    del module._modules["_spagh_lora"]
        self.lora_hooks.clear()
        self.lora_adapters = ()
        self.lora_scratch = 0

    def available_vram(self):
        free, _ = torch.cuda.mem_get_info(DEVICE)
        allocated = torch.cuda.memory_allocated(DEVICE)
        free += max(0, torch.cuda.memory_reserved(DEVICE) - allocated) - 384 * MIB
        if self.models.vram_gib:
            free = min(free, int(self.models.vram_gib * GIB) - allocated - 384 * MIB)
        return free

    def require_vram(self, size, component, *, evict=()):
        if self.memory.cache:
            try:
                self.memory.trim(size)
            except ValueError:
                pass
        free = self.available_vram()
        for name in evict:
            if size <= free:
                break
            if getattr(self, name) is not None:
                self.release(name)
                free = self.available_vram()
        if size > free:
            raise ValueError(f"{component} needs about {size / GIB:.2f} GiB of additional VRAM. "
                             "Free GPU memory, raise the VRAM budget, or reduce the resolution.")

    def park_inactive(self, name):
        before = torch.cuda.memory_allocated(DEVICE)
        for other in ("transformer", "vae", "vae_encoder"):
            if other == name or getattr(self, other) is None:
                continue
            if other in self.managed_components:
                self.memory.offload(other)
            elif self.memory_modes.get(other) == "dynamic":
                # Preserve CPU backing instead of re-reading the checkpoint next time.
                self.make_dynamic(other, lambda: None)
                self.memory.offload(other)
            else:
                self.release(other)
        torch.cuda.empty_cache()
        released = max(0, before - torch.cuda.memory_allocated(DEVICE))
        log.info("VRAM · Reserved GPU workspace for %s · %.0f MiB of inactive weights released",
                 name, released / MIB)

    def make_dynamic(self, name, check):
        self.memory.remove(name)
        component = getattr(self, name)
        try:
            component.to(device="cpu")
            self.managed_components.add(name)
            self.memory.add(name, component)
        except BaseException:
            self.release(name)
            raise
        torch.cuda.empty_cache()
        check()

    def load_component(self, name, model, loader, workspace, check, *, activate=True):
        if name in self.memory_modes and self.memory_modes[name] != model.memory_mode:
            self.release(name)
        component = getattr(self, name)
        incoming = model.signature[1] if component is None else 0
        # Image decoding needs space for large intermediate feature maps.
        if name in {"vae", "vae_encoder"} and self.available_vram() < workspace + incoming:
            self.park_inactive(name)
        others = tuple(other for other in ("vae_encoder", "vae", "transformer") if other != name)
        if component is None:
            load_on_gpu = model.memory_mode == "resident"
            if model.memory_mode == "dynamic" and not model.vram_gib:
                try:
                    self.require_vram(incoming + workspace, name, evict=others)
                    load_on_gpu = True
                except ValueError:
                    pass
            if load_on_gpu:
                self.require_vram(incoming + workspace, name, evict=others)
                component = loader(DEVICE)
            else:
                self.require_vram(workspace, name, evict=others)
                component = loader("cpu")
                self.memory.add(name, component)
                self.managed_components.add(name)
            setattr(self, name, component)
            self.resident[name] = model.identity
            self.memory_modes[name] = model.memory_mode
        if activate:
            if model.memory_mode == "dynamic":
                self.activate_component(name, workspace, check)
            else:
                self.require_vram(workspace, name, evict=others)
        return component

    def activate_component(self, name, workspace, check):
        others = tuple(other for other in ("vae_encoder", "vae", "transformer") if other != name)
        if name not in self.managed_components:
            try:
                self.require_vram(workspace, name, evict=others)
                log.info("VRAM · %s · Full GPU residency", name)
                return
            except ValueError:
                self.make_dynamic(name, check)
        base, groups = self.memory.models[name]
        needed = workspace + max((unit.size for unit in groups), default=0)
        if not base.loaded:
            needed += base.size
        self.require_vram(needed, name, evict=others)
        self.memory.activate(name, workspace, check)

    def check_ram(self):
        limit = self.models.ram_gib * GIB
        if (limit and self.process.memory_info().rss > limit) or psutil.virtual_memory().available < 512 * MIB:
            protected = {"diffusion_model": {"transformer"}, "vae": {"vae", "vae_encoder"}}.get(self.models.kind, set())
            unused = [name for name in ("transformer", "vae", "vae_encoder")
                      if name not in protected and getattr(self, name) is not None]
            if unused:
                self.release(*unused)
                gc.collect()
        if limit and self.process.memory_info().rss > limit:
            raise ValueError("The diffusion operation reached the configured process RAM budget.")
        if psutil.virtual_memory().available < 512 * MIB:
            raise ValueError("Diffusion needs at least 512 MiB of available system RAM to continue.")

    def checked(self, checkpoint):
        def run():
            checkpoint()
            self.check_ram()
        return run

    @contextmanager
    def operation(self, models, checkpoint):
        self.use(models)
        if backend := get_backend(models.family):
            backend.begin()
        check = self.checked(checkpoint)
        check()
        try:
            with torch.inference_mode(), torch.cuda.device(DEVICE):
                yield check
            check()
        except torch.cuda.OutOfMemoryError as exc:
            self.release("transformer", "vae", "vae_encoder")
            raise ValueError("Diffusion ran out of VRAM. Free GPU memory or reduce the image resolution.") from exc
        except ImportError as exc:
            raise ValueError(f"A diffusion dependency is unavailable. See the diffusion setup in README.md ({exc}).") from exc
        finally:
            self.memory.end()

    def encode(self, models, prompt, checkpoint):
        model = component(models, "text_encoder")
        backend = get_backend(model.family)
        with self.operation(model, checkpoint) as check:
            signature = model.identity
            key = signature, prompt
            if key in self.prompts:
                self.prompts.move_to_end(key)
                log.info("%s · Reused prompt conditioning", backend.label if backend else "Krea 2" if model.family == "krea2" else "Qwen")
                return self.prompts[key]
            if backend is None and self.tokenizer is None:
                from transformers import AutoTokenizer

                if not (weights.CONFIG / "processor" / "tokenizer.json").is_file():
                    raise ValueError("Qwen tokenizer files are missing. See the diffusion setup in README.md.")
                self.tokenizer = AutoTokenizer.from_pretrained(weights.CONFIG / "processor", local_files_only=True)
            if backend is not None:
                output = backend.encode(self, model, prompt, check)
            elif model.family == "krea2":
                log.info("Krea 2 · Loading text encoder %s", model.path.name)
                try:
                    output = krea2.encode_prompt(model.path, self.tokenizer, prompt, DEVICE, check,
                        load_model=lambda loader: self.load_component("text_encoder", model, loader, 512 * MIB, check))
                finally:
                    self.release("text_encoder")
            else:
                output = self.encode_qwen_prompt(model, prompt, check)
            result = QwenConditioning(signature, output, model.family)
            self.prompts[key] = result
            self.prompt_bytes += output.nbytes
            limit = min(64 * MIB, int(self.models.ram_gib * GIB / 32)) if self.models.ram_gib else 64 * MIB
            while self.prompt_bytes > limit:
                _, expired = self.prompts.popitem(last=False)
                self.prompt_bytes -= expired.embeddings.nbytes
            return result

    def encode_qwen_prompt(self, model, prompt, check):
        text = SYSTEM + USER_TURN.format(prompt.strip() or " ")
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        if len(tokens) > 4096:
            raise ValueError("The Qwen prompt exceeds 4096 tokens.")
        prefix_length = len(self.tokenizer.encode(SYSTEM, add_special_tokens=False))
        log.info("Qwen · Loading text encoder %s (%d tokens)", model.path.name, len(tokens))
        encoder = self.load_component("text_encoder", model,
            lambda device: weights.load_text_encoder(model.path, device, check), 512 * MIB, check)
        try:
            ids = torch.tensor([tokens], dtype=torch.long, device=DEVICE)
            return encoder(input_ids=ids, use_cache=False).last_hidden_state[:, prefix_length:].cpu().contiguous()
        finally:
            del encoder
            self.release("text_encoder")

    def prepare_transformer(self, model, workspace, rows, check):
        if self.lora_adapters != model.loras:
            self.release_loras()
        backend = get_backend(model.family)
        label = backend.label if backend else "Krea 2" if model.family == "krea2" else "Qwen"
        loader = backend.load_transformer if backend else krea2.load_transformer if model.family == "krea2" else weights.load_transformer
        if self.transformer is None:
            log.info("%s · Loading diffusion model %s", label, model.path.name)
        self.load_component("transformer", model,
            lambda device: loader(model.path, device, check), workspace, check, activate=False)
        if self.lora_adapters != model.loras:
            self.memory.remove("transformer")
            plans, resident_bytes, scratch_width = plan_loras(self.transformer, model.loras, check)
            if "transformer" not in self.managed_components:
                try:
                    self.require_vram(workspace + resident_bytes + 2 * rows * scratch_width,
                                      f"{label} sampling with LoRAs", evict=("vae_encoder", "vae"))
                except ValueError:
                    if model.memory_mode == "resident":
                        raise
                    self.make_dynamic("transformer", check)
                    self.memory.remove("transformer")
            adapter_device = "cpu" if "transformer" in self.managed_components else DEVICE
            self.lora_hooks = mount_loras(plans, adapter_device, check)
            self.lora_scratch = scratch_width
            self.lora_adapters = model.loras
            log.info("%s · Loaded %d LoRA(s) · %.1f MiB of adapter weights",
                     label, len(model.loras), resident_bytes / MIB)
        workspace += 2 * rows * self.lora_scratch
        if model.memory_mode == "dynamic":
            if "transformer" in self.managed_components and "transformer" not in self.memory.models:
                self.memory.add("transformer", self.transformer)
            self.activate_component("transformer", workspace, check)
        else:
            self.require_vram(workspace, f"{label} sampling", evict=("vae_encoder", "vae"))

    def sample(self, models, positive, negative, latent, seed, cfg, checkpoint, *, steps=8, sampler_name="euler",
               scheduler="turbo", denoise=1):
        model = component(models, "diffusion_model")
        backend = get_backend(model.family)
        if backend is None:
            candidate = get_backend(getattr(positive, "family", None))
            backend = candidate if getattr(candidate, "conditioning_backend", False) else None
        if backend:
            return backend.sample(self, model, positive, negative, latent, seed, cfg, checkpoint,
                                  steps=steps, sampler_name=sampler_name, scheduler=scheduler, denoise=denoise)
        if model.family == "seedvr2":
            from .seedvr2 import sample

            return sample(self, model, positive, negative, latent, seed, cfg, checkpoint, steps=steps,
                          sampler_name=sampler_name, scheduler=scheduler, denoise=denoise)
        is_krea = model.family == "krea2"
        label = "Krea 2" if is_krea else "Qwen"
        if is_krea and scheduler == "turbo":
            scheduler = "simple"
        sigmas = schedule(scheduler, steps, denoise, mu=1.15 if is_krea else .69)
        if not sigmas:
            return latent
        with self.operation(model, checkpoint) as check:
            if not isinstance(positive, QwenConditioning) or positive.family != model.family:
                expected = "Qwen3-VL 4B" if is_krea else "Qwen3-VL 8B INT8 ConvRot"
                raise ValueError(f"{label} needs conditioning from {expected}.")
            if latent.family is not None and latent.family != model.family:
                raise ValueError(f"{label} needs a latent from its own VAE or an empty latent.")
            if negative is not None and (not isinstance(negative, QwenConditioning)
                                         or positive.signature != negative.signature):
                raise ValueError("Encode the positive and negative prompts with the same text encoder.")
            if cfg != 1 and negative is None:
                raise ValueError("Connect negative conditioning when CFG differs from 1.")
            height, width = latent.height // 16, latent.width // 16
            tokens = height * width
            workspace = (max(512 * MIB, tokens * 176 * 1024) if is_krea
                         else max(768 * MIB, tokens * 256 * 1024))
            rows = tokens + max(positive.embeddings.shape[1], negative.embeddings.shape[1] if negative else 0)
            self.prepare_transformer(model, workspace, rows, check)

            generator = torch.Generator(device="cpu").manual_seed(seed)
            def packed(values):
                if is_krea:
                    return krea2.pack(values, height, width).to(DEVICE)
                return values.flatten(2).transpose(1, 2).contiguous().to(DEVICE)

            def noise():
                shape = (1, 16, 1, height * 2, width * 2) if is_krea else (1, 64, height, width)
                return packed(torch.randn(shape, generator=generator, dtype=torch.float32))

            samples = noise().mul_(sigmas[0])
            if latent.samples is not None:
                samples.add_(packed(latent.samples), alpha=1 - sigmas[0])
            timestep_values = torch.tensor(sigmas[:-1], dtype=torch.float32, device=DEVICE)
            times = {sigma: timestep_values[index:index + 1] for index, sigma in enumerate(sigmas[:-1])}

            def prepared(conditioning):
                if is_krea:
                    return krea2.predict_with(self.transformer, conditioning, times, height, width, DEVICE)
                from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21KVCache

                embeddings = conditioning.embeddings.to(device=DEVICE, dtype=torch.bfloat16)
                mask = torch.zeros((1, embeddings.shape[1] + tokens // 4), device=DEVICE, dtype=torch.bool)
                mask[:, embeddings.shape[1]:] = True
                cache = QwenImage21KVCache(len(self.transformer.transformer_blocks))
                mode = "extract"

                def predict(values, sigma):
                    nonlocal mode
                    output = self.transformer(
                        hidden_states=values.to(torch.bfloat16), encoder_hidden_states=embeddings,
                        timestep=times[sigma], img_shapes=[[(1, height, width)]], img_mask=mask,
                        kv_cache=cache, kv_cache_mode=mode, return_dict=False,
                    )[0][:, -tokens:].float()
                    mode = "cached"
                    return output

                return predict

            cond = prepared(positive)
            uncond = prepared(negative) if cfg != 1 else None

            def predict(values, sigma):
                check()
                direction = cond(values, sigma)
                if uncond is not None:
                    baseline = uncond(values, sigma)
                    direction = baseline + cfg * (direction - baseline)
                return direction

            total = len(sigmas) - 1
            interval = max(1, (total + 9) // 10)
            log.info("%s · Sampling %d × %d · %s / %s · CFG %g · denoise %g",
                     label, latent.width, latent.height, sampler_name, scheduler, cfg, denoise)
            for index, (sigma, following) in enumerate(zip(sigmas, sigmas[1:]), 1):
                if index == 1 or index == total or index % interval == 0:
                    log.info("%s · Denoising step %d/%d", label, index, total)
                velocity = predict(samples, sigma)
                samples = step(sampler_name, samples, velocity, sigma, following, predict, noise)
                if report := getattr(checkpoint, "report", None):
                    report(index / total)
            result = (krea2.unpack(samples, height, width) if is_krea
                      else samples.transpose(1, 2).reshape(1, 64, 1, height, width))
            return QwenLatent(latent.width, latent.height, result.contiguous().cpu(), model.family)

    def prepare_vae(self, model, width, height, check, *, encode=False):
        if model.family == "seedvr2":
            raise ValueError("Use the tiled SeedVR2 VAE nodes with this checkpoint.")
        name = "vae_encoder" if encode else "vae"
        direction = "encoding" if encode else "decoding"
        backend = get_backend(model.family)
        label = backend.label if backend else "Krea 2" if model.family == "krea2" else "Qwen"
        activation_bytes = 6 * 1024 if model.family == "qwen21" else 3 * 1024
        workspace = max(768 * MIB, width * height * activation_bytes)
        if getattr(self, name) is None:
            log.info("%s · Loading VAE for %s · %s", label, direction, model.path.name)
        loader = backend.load_vae if backend else krea2.load_vae if model.family == "krea2" else weights.load_vae
        vae = self.load_component(name, model,
            lambda device: loader(model.path, device, check, encode=encode), workspace, check)
        return vae

    @staticmethod
    def decode_vae(vae, values, *, tiled=None):
        previous = getattr(vae, "use_tiling", False)
        adjustable = tiled is not None and hasattr(vae, "enable_tiling")
        if adjustable:
            (vae.enable_tiling if tiled else vae.disable_tiling)()
        try:
            return vae.decode(values, return_dict=False)[0]
        finally:
            if adjustable:
                (vae.enable_tiling if previous else vae.disable_tiling)()

    def encode_image(self, models, image, checkpoint):
        model = component(models, "vae")
        if backend := get_backend(model.family):
            return backend.encode_image(self, model, image, checkpoint)
        width, height = image.width // 32 * 32, image.height // 32 * 32
        if width == 0 or height == 0:
            raise ValueError("Qwen VAE Encode needs an image at least 32 × 32 pixels.")
        model = component(models, "vae")
        with self.operation(model, checkpoint) as check:
            vae = self.prepare_vae(model, width, height, check, encode=True)
            if image.size != (width, height):
                left, top = (image.width - width) // 2, (image.height - height) // 2
                image = image.crop((left, top, left + width, top + height))
            is_krea = model.family == "krea2"
            pixels = torch.from_numpy(np.array(image.convert("RGB" if is_krea else "RGBA")))
            pixels = pixels.to(DEVICE, torch.float32).div_(127.5).sub_(1).to(torch.bfloat16)
            pixels = pixels.permute(2, 0, 1).unsqueeze(0).unsqueeze(2)
            # The first half of the posterior holds its deterministic mode.
            # The encoder's temporal cache is unnecessary for a single frame.
            modes = (vae.encode(pixels).latent_dist.mode() if is_krea
                     else vae.quant_conv(vae.encoder(pixels)).chunk(2, dim=1)[0]).float()
            mean = modes.new_tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
            std = modes.new_tensor(vae.config.latents_std).view(1, -1, 1, 1, 1)
            return QwenLatent(width, height, modes.sub_(mean).div_(std).cpu(), model.family)

    def decode(self, models, latent, checkpoint, *, tiled=None):
        model = component(models, "vae")
        if backend := get_backend(model.family):
            return backend.decode(self, model, latent, checkpoint, tiled=tiled)
        if latent.family is not None and latent.family != model.family:
            raise ValueError("The VAE and latent belong to different model families.")
        with self.operation(model, checkpoint) as check:
            vae = self.prepare_vae(model, latent.width, latent.height, check)
            values = latent.samples
            is_krea = model.family == "krea2"
            channels, stride = (16, 8) if is_krea else (64, 16)
            if values is None:
                shape = (1, channels, 1, latent.height // stride, latent.width // stride)
                values = torch.zeros(shape, dtype=torch.bfloat16, device=DEVICE)
            values = values.to(device=DEVICE, dtype=torch.bfloat16)
            mean = values.new_tensor(vae.config.latents_mean).view(1, channels, 1, 1, 1)
            std = values.new_tensor(vae.config.latents_std).view(1, channels, 1, 1, 1)
            # Single-image decoding skips the copies for the VAE's video feature cache.
            values = values * std + mean
            if is_krea or tiled:
                pixels = self.decode_vae(vae, values, tiled=tiled)
            else:
                values = values.squeeze(2).contiguous(memory_format=torch.channels_last).unsqueeze(2)
                with guard(vae.decoder, torch):
                    pixels = vae.decoder(vae.post_quant_conv(values), first_chunk=True)
            rgba = ((pixels[0, :, 0].float() + 1) * 127.5).clamp_(0, 255).round_().to(torch.uint8)
            return Image.fromarray(rgba.permute(1, 2, 0).contiguous().cpu().numpy())


runtime = QwenRuntime()
