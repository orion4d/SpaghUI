"""FLUX.2 Klein components, dynamic reference conditioning and shared FLUX.2 VAE."""
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
import hashlib

from diffusion.cache_pressure import guard
from diffusion.values import QwenConditioning, QwenLatent, component
from studio_log import log
from .moss_modular import pack_latents, unpack_latents

MIB = 2 ** 20
MAX_IMAGES = 16
_PROMPTS = OrderedDict()
_REFERENCES = OrderedDict()


@dataclass(frozen=True)
class KleinConditioning(QwenConditioning):
    references: tuple = ()
    context_signature: str = ""


@lru_cache(maxsize=1)
def tokenizer():
    from transformers import AutoTokenizer
    from .builders import ASSETS
    return AutoTokenizer.from_pretrained(ASSETS / "qwen3/tokenizer", local_files_only=True)


def encoder_family(model):
    if model.family == "zimage":
        return "klein4"  # Qwen3 4B is shared with Z-Image; the conditioning differs.
    if model.family == "klein9":
        return "klein9"
    raise ValueError("Choose Qwen3 4B for Klein 4B, or Qwen3 8B for Klein 9B.")


def remember(cache, key, value, size):
    if size > 64 * MIB:
        return
    cache[key] = (value, size)
    cache.move_to_end(key)
    while sum(entry[1] for entry in cache.values()) > 64 * MIB:
        cache.popitem(last=False)


def encode_prompts(runtime, model, prompts, checkpoint):
    from diffusers import Flux2KleinPipeline
    from . import builders

    family = encoder_family(model)
    keys = [(model.identity, family, prompt) for prompt in prompts]
    for key in keys:
        if key in _PROMPTS: _PROMPTS.move_to_end(key)
    missing = list(dict.fromkeys(key for key in keys if key not in _PROMPTS))
    if missing:
        processor = tokenizer()
        for _, _, prompt in missing:
            formatted = processor.apply_chat_template([{"role": "user", "content": prompt}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False)
            if len(processor.encode(formatted, add_special_tokens=False)) > 512:
                raise ValueError("The FLUX.2 Klein prompt exceeds 512 tokens.")
        with runtime.operation(model, checkpoint) as check:
            runtime.park_inactive("text_encoder")
            encoder = runtime.load_component("text_encoder", model,
                lambda device: builders.text_encoder(family, str(model.path), check).to(device), 768 * MIB, check)
            try:
                for key in missing:
                    check()
                    log.info("FLUX.2 %s · Encoding prompt", family.replace("klein", "Klein ") + "B")
                    value = Flux2KleinPipeline._get_qwen3_prompt_embeds(
                        encoder, processor, key[2], device=runtime.memory.device).cpu().contiguous()
                    remember(_PROMPTS, key, value, value.nbytes)
            finally:
                del encoder
                runtime.release("text_encoder")
    for key in keys:
        _PROMPTS.move_to_end(key)
    return [_PROMPTS[key][0] for key in keys]


def aligned_image(image):
    from PIL import Image
    image = image.convert("RGBA")
    background = Image.new("RGBA", image.size, "white")
    image = Image.alpha_composite(background, image).convert("RGB")
    size = tuple(max(16, round(value / 16) * 16) for value in image.size)
    return image.resize(size, Image.Resampling.LANCZOS) if image.size != size else image


def encode(models, vae, prompt, negative, images, checkpoint):
    from diffusion import qwen_runtime

    model = component(models, "text_encoder")
    family = encoder_family(model)
    if len(images) > MAX_IMAGES:
        raise ValueError(f"Connect at most {MAX_IMAGES} reference images.")
    checkpoint()
    images = [aligned_image(image) for image in images if image is not None]
    vae = component(vae, "vae") if vae is not None else None
    if images and (vae is None or vae.family not in ("flux2", "moss")):
        raise ValueError("Connect a FLUX.2 VAE to encode reference images.")
    runtime = qwen_runtime()
    begin()
    references, reference_keys = [], []
    for image in images:
        checkpoint()
        key = (vae.identity, image.size, hashlib.sha256(image.tobytes()).hexdigest())
        if key in _REFERENCES:
            _REFERENCES.move_to_end(key)
            value = _REFERENCES[key][0]
        else:
            value = runtime.encode_image(vae, image, checkpoint)
            remember(_REFERENCES, key, value, value.samples.nbytes)
        references.append(value)
        reference_keys.append(key)
    positive, baseline = encode_prompts(runtime, model, (prompt, negative), checkpoint)
    signature = hashlib.sha256(repr((model.identity, family, reference_keys)).encode()).hexdigest()
    def conditioning(value):
        return KleinConditioning(model.identity, value, family, tuple(references), signature)
    dimensions = images[0].size if images else (1024, 1024)
    return conditioning(positive), conditioning(baseline), QwenLatent(*dimensions, family="flux2")


def begin():
    from . import runtime
    if runtime._cached is not None:
        runtime.release()


def ids(height, width, time, device):
    import torch
    return torch.cartesian_prod(torch.tensor([time],device=device),torch.arange(height,device=device),
        torch.arange(width,device=device),torch.tensor([0],device=device)).unsqueeze(0)


def sigmas_for(name, steps, denoise, tokens):
    import numpy as np
    from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu
    from diffusion.sampling import schedule, flow_shift
    name = "simple" if name == "turbo" else name
    if denoise <= 0:
        return name, ()
    total = steps if denoise > .9999 else int(steps / denoise)
    if total > 10000:
        raise ValueError("Increase Denoise or reduce Steps.")
    mu = compute_empirical_mu(tokens, total)
    if name != "simple":
        return name, schedule(name, steps, denoise, mu=mu)
    values = flow_shift(np.linspace(1., 1 / total, total), mu)
    if denoise <= .9999:
        values = values[-steps:]
    return name, (*map(float, values), 0.)


class KleinBackend:
    def __init__(self, family):
        self.family = family
        self.label = "FLUX.2 Klein " + ("4B" if family == "klein4" else "9B")

    def matches(self, checkpoint, keys, kind):
        if kind == "diffusion_model" and {"img_in.weight","txt_in.weight"} <= keys:
            width, context = (3072,7680) if self.family == "klein4" else (4096,12288)
            return (checkpoint.get_slice("img_in.weight").get_shape() == [width,128]
                    and checkpoint.get_slice("txt_in.weight").get_shape() == [width,context])
        if kind == "text_encoder" and self.family == "klein9" and "model.embed_tokens.weight" in keys:
            return (checkpoint.get_slice("model.embed_tokens.weight").get_shape() == [151936,4096]
                    and not any(key.startswith(("visual.","model.visual.")) for key in keys))
        return False

    begin = staticmethod(begin)

    def encode(self, runtime, model, prompt, check):
        return encode_prompts(runtime, model, (prompt,), check)[0]

    def load_transformer(self, path, device, check):
        from . import builders
        return builders.transformer(self.family, str(path), check).to(device)

    def sample(self, runtime, model, positive, negative, latent, seed, cfg, checkpoint, *,
               steps=4, sampler_name="euler", scheduler="simple", denoise=1):
        import torch
        from diffusion.sampling import step
        if not isinstance(positive, QwenConditioning) or positive.family != self.family:
            raise ValueError(f"{self.label} needs conditioning from its matching Text Encode FLUX.2 Klein node.")
        if negative is not None and (negative.family != self.family or negative.signature != positive.signature):
            raise ValueError("Use the matching Klein text encoder for both prompts.")
        if cfg != 1 and negative is None:
            raise ValueError("Connect Negative when CFG differs from 1.")
        references = getattr(positive, "references", ())
        if negative is not None and getattr(negative,"context_signature","") != getattr(positive,"context_signature",""):
            raise ValueError("Use Positive and Negative from the same Klein reference context.")
        if latent.family not in (None,"flux2","moss",self.family) or latent.width % 16 or latent.height % 16:
            raise ValueError("Use a FLUX.2 latent with dimensions divisible by 16.")
        height, width = latent.height // 16, latent.width // 16
        expected = (1,128,height,width)
        if latent.samples is not None and tuple(latent.samples.shape) != expected:
            raise ValueError("The latent does not match the FLUX.2 128-channel packed format.")
        scheduler, sigmas = sigmas_for(scheduler, steps, denoise, height * width)
        if not sigmas:
            return latent
        with runtime.operation(model, checkpoint) as check:
            device = runtime.memory.device
            rows = height*width + sum(ref.width*ref.height//256 for ref in references) + positive.embeddings.shape[1]
            runtime.prepare_transformer(model,max(768*MIB,rows*256*1024+256*MIB),rows,check)
            def pack(value):
                return value.flatten(2).transpose(1,2).contiguous().to(device)
            generator = torch.Generator("cpu").manual_seed(seed)
            def noise():
                return pack(torch.randn(expected,generator=generator,dtype=torch.float32))
            samples = noise().mul_(sigmas[0])
            if latent.samples is not None:
                samples.add_(pack(latent.samples),alpha=1-sigmas[0])
            target_ids = ids(height,width,0,device)
            reference_values, reference_ids = [], []
            for index,reference in enumerate(references,1):
                shape=(1,128,reference.height//16,reference.width//16)
                if reference.samples is None or tuple(reference.samples.shape)!=shape:
                    raise ValueError("A FLUX.2 reference latent has an invalid shape.")
                reference_values.append(pack(reference.samples))
                reference_ids.append(ids(shape[2],shape[3],index*10,device))
            image_ids=torch.cat([target_ids,*reference_ids],dim=1)
            prefix=torch.cat(reference_values,dim=1) if reference_values else None

            def prepared(condition):
                embedding=condition.embeddings.to(device=device,dtype=torch.bfloat16)
                text_ids=torch.zeros(1,embedding.shape[1],4,device=device,dtype=torch.long)
                text_ids[0,:,3]=torch.arange(embedding.shape[1],device=device)
                def velocity(values,sigma):
                    check()
                    hidden=values.to(torch.bfloat16)
                    if prefix is not None:
                        hidden=torch.cat([hidden,prefix.to(torch.bfloat16)],dim=1)
                    return runtime.transformer(hidden_states=hidden,
                        timestep=torch.tensor([sigma],device=device,dtype=torch.float32),guidance=None,
                        encoder_hidden_states=embedding,txt_ids=text_ids,img_ids=image_ids,
                        return_dict=False)[0][:,:height*width].float()
                return velocity
            cond=prepared(positive)
            uncond=prepared(negative) if cfg != 1 else None
            def predict(values,sigma):
                value=cond(values,sigma)
                if uncond:
                    base=uncond(values,sigma)
                    value=base+cfg*(value-base)
                return value
            log.info("%s · Sampling %d × %d · %d reference(s) · %s / %s",self.label,
                     latent.width,latent.height,len(references),sampler_name,scheduler)
            with guard(runtime.transformer,torch):
                for index,(sigma,following) in enumerate(zip(sigmas,sigmas[1:]),1):
                    samples=step(sampler_name,samples,predict(samples,sigma),sigma,following,predict,noise)
                    check()
                    if report:=getattr(checkpoint,"report",None):report(index/(len(sigmas)-1))
                    log.info("%s · Denoising step %d/%d",self.label,index,len(sigmas)-1)
            return QwenLatent(latent.width,latent.height,
                samples.transpose(1,2).reshape(expected).contiguous().cpu(),"flux2")


class Flux2VAEBackend:
    label = "FLUX.2 VAE"
    begin = staticmethod(begin)

    @staticmethod
    def matches(checkpoint, keys, kind):
        return (kind=="vae" and "bn.running_mean" in keys and "decoder.conv_in.weight" in keys
                and checkpoint.get_slice("bn.running_mean").get_shape()==[128]
                and checkpoint.get_slice("decoder.conv_in.weight").get_shape()[0]==512)

    @staticmethod
    def load_vae(path, device, check, *, encode=False):
        from . import builders
        vae=builders.vae("klein4",str(path),check)
        vae.enable_tiling()
        return vae.to(device)

    def encode_image(self,runtime,model,image,checkpoint):
        import numpy as np
        import torch
        image=aligned_image(image)
        with runtime.operation(model,checkpoint) as check:
            vae=runtime.prepare_vae(model,image.width,image.height,check,encode=True)
            pixels=torch.from_numpy(np.array(image)).permute(2,0,1).unsqueeze(0)
            pixels=pixels.to(device=runtime.memory.device,dtype=vae.dtype).div_(127.5).sub_(1)
            with guard(vae.encoder,torch):
                value=pack_latents(vae.encode(pixels).latent_dist.mode())
            mean=vae.bn.running_mean.to(value).view(1,-1,1,1)
            std=(vae.bn.running_var+vae.config.batch_norm_eps).sqrt().to(value).view(1,-1,1,1)
            check()
            return QwenLatent(image.width,image.height,((value-mean)/std).contiguous().cpu(),"flux2")

    def decode(self,runtime,model,latent,checkpoint,*,tiled=None):
        import torch
        from PIL import Image
        if latent.family not in (None,"flux2","klein4","klein9","moss"):
            raise ValueError("Connect a latent from the FLUX.2 VAE or a Klein sampler.")
        with runtime.operation(model,checkpoint) as check:
            vae=runtime.prepare_vae(model,latent.width,latent.height,check)
            expected=(1,128,latent.height//16,latent.width//16)
            value=latent.samples if latent.samples is not None else torch.zeros(expected)
            if tuple(value.shape)!=expected:
                raise ValueError("The latent does not match the FLUX.2 128-channel packed format.")
            value=value.to(device=runtime.memory.device,dtype=vae.dtype)
            mean=vae.bn.running_mean.to(value).view(1,-1,1,1)
            std=(vae.bn.running_var+vae.config.batch_norm_eps).sqrt().to(value).view(1,-1,1,1)
            with guard(vae.decoder,torch):
                pixels=runtime.decode_vae(vae,unpack_latents(value*std+mean),tiled=tiled)
            array=((pixels[0].float()+1)*127.5).clamp_(0,255).round_().to(torch.uint8)
            check()
            return Image.fromarray(array.permute(1,2,0).contiguous().cpu().numpy())


def definitions():
    from dataclasses import replace
    from utility_fields import number,slot,text,utility
    def run(models,*values,checkpoint):
        images,(vae,prompt,negative)=values[:MAX_IMAGES],values[MAX_IMAGES:]
        return encode(models,vae,prompt,negative,images,checkpoint)
    node=utility("Text Encode FLUX.2 Klein","Conditioning",run,(
        slot("models","Text Encoder","text_encoder",accepts=("text_encoder","diffusion_models")),
        *(slot(f"image_{index}",f"Image {index}","image",optional=True) for index in range(1,MAX_IMAGES+1)),
        slot("vae","VAE","vae",optional=True,accepts=("vae","diffusion_models")),
        text("prompt","Prompt",multiline=True,maximum=20000),
        text("negative","Negative prompt",multiline=True,maximum=20000),
    ),(("positive","Positive","conditioning"),("negative","Negative","conditioning"),("latent","Latent","latent")),
        category="Diffusion",icon="T",editor="text",uses_checkpoint=True,volatile=True,
        description="Klein 4B/9B conditioning for KSampler. Image inputs grow on connection, up to 16. "
                    "Connect a FLUX.2 VAE for edits. The first image sets the latent size, aligned to 16 pixels.")
    def empty(width,height):
        if width%16 or height%16:raise ValueError("FLUX.2 dimensions must be multiples of 16.")
        return QwenLatent(width,height,family="flux2")
    latent=utility("FLUX.2 Empty Latent","Latents",empty,(
        number("width","Width",1024,minimum=16,maximum=4096,step=1),
        number("height","Height",1024,minimum=16,maximum=4096,step=1),
    ),(("out","Latent","latent"),),category="Diffusion",icon="▧")
    return {"klein_text_encode":replace(node,dynamic_port_pattern=r"^image_(\d+)$"),
            "flux2_empty_latent":latent}
