"""Native local pipelines for Klein, Qwen 2.1 Edit, Z-Image and MOSS."""
import gc
import inspect
from pathlib import Path
import threading
from time import perf_counter
import torch
from studio_log import log
from . import builders
from .memory import configure, inference_stages
from .files import defaults, path, COMPONENTS, family_for

_LOCK=threading.RLock()
_cached=None


def release():
    global _cached
    with _LOCK:
        if _cached:
            pipe=_cached[1]
            if hasattr(pipe,"remove_all_hooks"):pipe.remove_all_hooks()
            pipe.to("cpu")
            _cached=None
            del pipe
        gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()


def processor():
    from transformers import AutoTokenizer,Qwen3VLProcessor,AutoImageProcessor,AutoVideoProcessor
    tokenizer=AutoTokenizer.from_pretrained(str(builders.QWEN/"processor"),local_files_only=True)
    directory=str(builders.ASSETS/"qwen21/processor")
    return Qwen3VLProcessor(image_processor=AutoImageProcessor.from_pretrained(directory,local_files_only=True),
                           video_processor=AutoVideoProcessor.from_pretrained(directory,local_files_only=True),
                           tokenizer=tokenizer,chat_template=(Path(directory)/"chat_template.jinja").read_text(encoding="utf-8"))


def prepare(family,paths,memory,check):
    global _cached
    key=(family,memory,*(tuple((str(p),p.stat().st_size,p.stat().st_mtime_ns)) for p in paths))
    if _cached and _cached[0]==key:return _cached[1]
    release()
    # The existing native runtime has a separate cache; release its inactive GPU components.
    from diffusion import qwen_runtime
    qwen_runtime().release("transformer","text_encoder","vae","vae_encoder")
    from diffusers import Flux2KleinPipeline,QwenImage21Pipeline,ZImagePipeline,FlowMatchEulerDiscreteScheduler
    from transformers import AutoTokenizer
    log.info("%s · Loading local transformer", family)
    transformer=builders.transformer(family,str(paths[0]),check);check()
    log.info("%s · Loading local text encoder", family)
    text=builders.text_encoder(family,str(paths[1]),check);check()
    log.info("%s · Loading local VAE", family)
    vae=builders.vae(family,str(paths[2]),check);check()
    if family.startswith("klein"):
        cfg=builders.config("klein4","scheduler","scheduler_config.json")
        tokenizer=AutoTokenizer.from_pretrained(str(builders.ASSETS/"qwen3/tokenizer"),local_files_only=True)
        pipe=Flux2KleinPipeline(scheduler=FlowMatchEulerDiscreteScheduler.from_config(cfg),vae=vae,
                               text_encoder=text,tokenizer=tokenizer,transformer=transformer,is_distilled=True)
    elif family=="qwen21":
        cfg=builders.config(family,"scheduler","scheduler_config.json")
        pipe=QwenImage21Pipeline(scheduler=FlowMatchEulerDiscreteScheduler.from_config(cfg),vae=vae,
                                text_encoder=text,processor=processor(),transformer=transformer)
    elif family=="zimage":
        tokenizer=AutoTokenizer.from_pretrained(str(builders.ASSETS/"qwen3/tokenizer"),local_files_only=True)
        cfg=builders.config(family,"scheduler","scheduler_config.json")
        pipe=ZImagePipeline(scheduler=FlowMatchEulerDiscreteScheduler.from_config(cfg),vae=vae,
                            text_encoder=text,tokenizer=tokenizer,transformer=transformer)
    else:
        from .vendor.moss import MOSSImagePipeline,MOSSImageScheduler
        tokenizer=AutoTokenizer.from_pretrained(str(builders.ASSETS/"moss/tokenizer"),local_files_only=True)
        pipe=MOSSImagePipeline(transformer,MOSSImageScheduler(),text,tokenizer,vae)
    if hasattr(vae,"enable_tiling"):vae.enable_tiling()
    configure(pipe,memory,family)
    pipe.set_progress_bar_config(disable=True)
    _cached=(key,pipe)
    return pipe


def generate(kind,variant,mode,transformer_path,text_encoder_path,vae_path,prompt,negative,width,height,seed,steps,cfg,memory,image,image2,image3,checkpoint):
    if not torch.cuda.is_available():raise ValueError("Local image generation requires a CUDA GPU.")
    if width%16 or height%16:raise ValueError("Width and Height must be multiples of 16.")
    if memory not in {"offload","resident"}:raise ValueError("Choose a valid memory mode.")
    references=[img for img in (image,image2,image3) if img is not None]
    if mode=="edit" and not references:raise ValueError("Connect an image to use Edit mode.")
    family=family_for(kind,variant)
    selected=defaults(kind,variant)
    paths=[path(value,selected[key]) for key,value in zip(COMPONENTS,(transformer_path,text_encoder_path,vae_path))]
    step_started=None
    def callback(pipe,index,timestep,values):
        nonlocal step_started
        checkpoint()
        torch.cuda.synchronize()
        now=perf_counter()
        if step_started is None:
            log.info("%s · Step %d/%d complete",family,index+1,steps)
        else:
            log.info("%s · Step %d/%d · %.2f s",family,index+1,steps,now-step_started)
        step_started=now
        if report:=getattr(checkpoint,"report",None):report((index+1)/steps)
        return values
    with _LOCK:
        checkpoint()
        try:
            pipe=prepare(family,paths,memory,checkpoint)
            arguments={"prompt":prompt,"negative_prompt":negative,"width":width,"height":height,
                       "num_inference_steps":steps,"generator":torch.Generator("cpu").manual_seed(seed),
                       "guidance_scale":cfg,"true_cfg_scale":cfg,"callback_on_step_end":callback}
            if family=="qwen21" and variant=="turbo":
                from diffusion.sampling import schedule
                arguments["sigmas"]=list(schedule("turbo",steps,1)[:-1])
            if mode=="edit":
                arguments["image"]=references
            if family=="moss":arguments["max_sequence_length"]=1024
            signature=inspect.signature(pipe.__call__)
            arguments={key:value for key,value in arguments.items() if key in signature.parameters}
            log.info("%s · %s · %d × %d · %d steps",family,mode,width,height,steps)
            with inference_stages(pipe,family,checkpoint):
                result=pipe(**arguments).images[0]
            checkpoint()
            return result
        except torch.cuda.OutOfMemoryError as exc:
            release()
            raise ValueError("Not enough VRAM. Use CPU offload or reduce the image size.") from exc
        finally:
            if _cached:
                cached=_cached[1]
                if hasattr(cached,"maybe_free_model_hooks"):cached.maybe_free_model_hooks()
