"""Scoped device residency and P0 synthetic diagnostic probes."""
from contextlib import contextmanager
from time import perf_counter, monotonic
import torch
from .weights import inspect,load_block,load_transformer
from .transformer import Config,rotary
from .geometry import positions

@contextmanager
def phase(module,ref,tag,reserve,check):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise ValueError('Real probes need a BF16-capable CUDA GPU.')
    from ..dynamic_vram import DynamicVRAM
    budget=ref.vram_gib
    if not budget and ref.memory_mode=="dynamic":
        total=torch.cuda.get_device_properties(0).total_memory/2**30
        # Reserve WDDM/driver headroom, scaling with physical GPU capacity.
        budget=max(1.,total-min(2.,max(.75,total*.10)))
    if ref.memory_mode not in ('dynamic','resident'):raise ValueError('Unknown memory mode.')
    def available():
        free,_=torch.cuda.mem_get_info(0);used=torch.cuda.memory_allocated(0);free+=max(0,torch.cuda.memory_reserved(0)-used)
        if budget:free=min(free,int(budget*2**30)-used)
        return max(0,free-384*2**20)
    last_ram_check=None
    def checked():
        nonlocal last_ram_check
        check()
        # The cancellation checkpoint still runs for every layer. Magic Prompt
        # executes 36+ layers per token, so sample OS-wide memory pressure at a
        # short interval instead of doing thousands of redundant system calls.
        if tag=='ideogram46.magic_prompt':
            now=monotonic()
            if last_ram_check is not None and now-last_ram_check<.2:return
            last_ram_check=now
        import psutil
        if psutil.virtual_memory().available<256*2**20:
            raise ValueError("Ideogram needs at least 256 MiB available system RAM.")
        if ref.ram_gib and psutil.Process().memory_info().rss>ref.ram_gib*2**30:
            raise ValueError("Ideogram reached the selected process RAM budget.")
    mem=DynamicVRAM('cuda:0',available)
    try:
        mem.add(tag,module)
        if ref.memory_mode=='resident':
            base,groups=mem.models[tag];need=reserve+base.size+sum(x.size for x in groups)
            if available()<need:raise ValueError(f'Full GPU needs {need/2**30:.2f} GiB under the selected budget.')
        checked()
        mem.activate(tag,reserve,checked)
        yield mem
    finally:mem.remove(tag);torch.cuda.empty_cache()


def stats(y,start,**extra):
    if y.is_cuda:torch.cuda.synchronize(y.device)
    if not torch.isfinite(y).all():raise ValueError('Nonfinite probe output.')
    return {'shape':list(y.shape),'rms':float(y.float().square().mean().sqrt()),'seconds':round(perf_counter()-start,3),**extra,'status':'synthetic forward, not numerical parity'}

@torch.inference_mode()
def block_probe(ref,index,check):
    check();t=perf_counter();m=load_block(ref.path,index,check);c=Config()
    with phase(m,ref,'ideogram46.block',256*2**20,check):
        gen=torch.Generator(device='cuda:0').manual_seed(42)
        x=torch.randn(1,64,c.width,device='cuda:0',dtype=torch.bfloat16,generator=gen)
        mod=torch.randn(1,1,c.time_width,device='cuda:0',dtype=torch.bfloat16,generator=gen)
        pos=torch.arange(64,device='cuda:0')[:,None].expand(-1,3)
        return stats(m(x,rotary(pos,c,x.dtype),mod),t,index=index)

@torch.inference_mode()
def transformer_probe(ref,check):
    from .lora import mounted
    t=perf_counter();m=load_transformer(ref.path,check);c=m.config
    with mounted(m,ref.loras,check) as (adapter_bytes,scratch):
        with phase(m,ref,'ideogram46.dit',512*2**20+2*64*scratch,check):
            gen=torch.Generator(device='cuda:0').manual_seed(42)
            def rand(shape):return torch.randn(shape,device='cuda:0',dtype=torch.bfloat16,generator=gen)
            text=rand((1,8,c.text_width));refs=rand((1,4,c.reference_channels));noise=rand((1,16,c.channels));pos=positions(8,[(2,2)],(4,4),'cuda:0')
            return stats(m(text,refs,noise,.5,pos,check=check),t,layers=c.layers,adapter_bytes=adapter_bytes)

@torch.inference_mode()
def text_probe(ref,check):
    from .text_encoder import load_text,tokenize
    t=perf_counter();ids=tokenize('A red cube on a blue table.');m=load_text(ref.path,check)
    with phase(m,ref,'ideogram46.qwen',512*2**20,check):
        out=m(ids.to('cuda:0'),check)
        return stats(out,t,layers=36,taps=13,tokens=ids.shape[1])

@torch.inference_mode()
def vae_probe(ref,check):
    from ..flux2_vae.weights import load_vae
    t=perf_counter();m=load_vae(ref.path,'encoder',check)
    with phase(m,ref,'ideogram46.vae.encoder',384*2**20,check):
        # A fixed synthetic RGB gradient, not a user prompt or reference image.
        pixels=torch.linspace(-1,1,256,device='cuda:0',dtype=torch.bfloat16)[None,None,None,:].expand(1,3,256,256).contiguous()
        z=m(pixels);enc=stats(z,t);z=z.cpu()
    del m,pixels
    t=perf_counter();m=load_vae(ref.path,'decoder',check)
    with phase(m,ref,'ideogram46.vae.decoder',384*2**20,check):
        dec=stats(m(z.to('cuda:0')),t)
    return {'encoder':enc,'decoder':dec,'note':'raw VAE only; no model-specific normalization or tiling tested'}
