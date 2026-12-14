"""Native Ideogram generation, editing and diagnostic nodes."""
import json
from diffusion.values import component
from utility_fields import slot,flag,number,utility,choice

def diagnostic(dit,text,vae,gpu,index,probe_mode,*,checkpoint):
    from diffusion.ideogram46.probe import block_probe,transformer_probe,text_probe,vae_probe,inspect
    report={};refs={}
    for role,kind,value in (('dit','diffusion_model',dit),('text','text_encoder',text),('vae','vae',vae)):
        if value is None:continue
        ref=component(value,kind);refs[role]=ref;st=ref.path.stat()
        if (st.st_mtime_ns,st.st_size)!=ref.signature:raise ValueError('Checkpoint changed; reselect it.')
        if ref.loras and (role!='dit' or not gpu or probe_mode!='full'):raise ValueError('LoRA requires the full DiT probe.')
        report[role]=inspect(ref.path,role,checkpoint)
    if not report:raise ValueError('Connect at least one checkpoint.')
    if gpu:
        if 'dit' in refs:report['dit_probe']=transformer_probe(refs['dit'],checkpoint) if probe_mode=='full' else block_probe(refs['dit'],index,checkpoint)
        if 'text' in refs:report['text_probe']=text_probe(refs['text'],checkpoint)
        if 'vae' in refs:report['vae_probe']=vae_probe(refs['vae'],checkpoint)
    return json.dumps(report,indent=2,ensure_ascii=False)

NODES={'ideogram46_diagnostic':utility('Ideogram 4.6 P0 Diagnostic','Ideogram 4.6',diagnostic,(
    slot('dit','Diffusion Model','diffusion_model',optional=True),slot('text','Qwen3-VL 8B','text_encoder',optional=True),slot('vae','Flux 2 VAE','vae',optional=True),
    flag('gpu','Run GPU probes',False,socket=False),number('block','Block index',0,minimum=0,maximum=33,step=1),choice('probe_mode','DiT probe','block',(('block','One block'),('full','Full transformer')))),(('out','Report','text'),),category='Diffusion',icon='T',volatile=True,uses_checkpoint=True,run_target=True,description='Header checks and optional synthetic GPU forward of connected components. Full DiT probe supports model-only LoRA. No weights downloaded.')}

# P1 complete image pipeline, with separate native loaders and editable caption.
from dataclasses import replace
from utility_fields import text

MAX_REFERENCE_SOCKETS=50

def generate(*args,checkpoint):
    from diffusion.ideogram46.runtime import generate as run
    refs=[im for im in args[:MAX_REFERENCE_SOCKETS] if im is not None]
    dit,encoder,vae,prompt,width,height,seed,steps,size_mode,*optional=args[MAX_REFERENCE_SOCKETS:]
    sampler=optional[0] if optional else "euler"
    if size_mode=='reference' and refs:
        from diffusion.ideogram46.runtime import reference_size
        width,height=reference_size(*refs[0].size)
    image=run(dit,encoder,vae,prompt,width,height,seed,steps,refs,checkpoint,sampler=sampler)
    if size_mode=='reference' and refs and image.size!=refs[0].size:
        from PIL import Image
        # Do not enlarge beyond the validated original canvas limits.
        w,h=refs[0].size
        if 256<=min(w,h) and max(w,h)<=8192 and w*h<=4096**2 and max(w,h)<=6*min(w,h):
            image=image.resize((w,h),Image.Resampling.BICUBIC)
    return image

NODES['ideogram46_generate']=replace(utility('Ideogram 4.6 Generate','Ideogram 4.6',generate,(
    *(slot(f'image{i}',f'Reference {i}','image',optional=True) for i in range(1,MAX_REFERENCE_SOCKETS+1)),
    slot('dit','Diffusion Model','diffusion_model'),slot('encoder','Text Encoder','text_encoder'),slot('vae','VAE','vae'),
    text('prompt','Caption','{"high_level_description":"A cozy sunlit reading room","compositional_deconstruction":{"background":"A warm wooden room with a large window","elements":[{"type":"obj","desc":"A red armchair and a small wooden table"}]}}',multiline=True,maximum=65536),
    number('width','Width',512,minimum=256,maximum=8192,step=16),number('height','Height',512,minimum=256,maximum=8192,step=16),
    number('seed','Seed',42,minimum=0,maximum=2**53-1,step=1),number('steps','Steps',12,minimum=1,maximum=200,step=1),
    choice('size_mode','Output size','manual',(('manual','Manual'),('reference','Match first reference'))),
    choice('sampler','Sampler','euler',(('euler','Euler'),('euler_ancestral','Euler ancestral'),('heun','Heun'))),
    ),(('out','Image','image'),),category='Diffusion',icon='T',editor='text',uses_checkpoint=True,volatile=True,
    description='Native Ideogram 4.6 generation, Euler 12-step preset; alternate samplers are experimental. Model-only LoRA supported. Local inference; model license and applicable deployment requirements apply. Connect references in order.'),
    dynamic_port_pattern=r'^image(?<index>\d+)$',compact_dynamic_ports=True)

# Optional standalone post-processing: does not affect the validated T2I node.
def restore_edit(image,reference,mask,enabled,threshold,blur,feather,shade_match,*,checkpoint):
    from diffusion.ideogram46.snapback import snapback
    return snapback(image,reference,mask=mask,enabled=enabled,threshold=threshold,
                    blur=blur,feather=feather,shade_match=shade_match,check=checkpoint)

NODES['ideogram46_snapback']=utility('Ideogram 4.6 Snapback','Ideogram 4.6',restore_edit,(
    slot('image','Edited image','image'),slot('reference','First reference','image'),
    slot('mask','Keep edit mask','image',optional=True),flag('enabled','Enabled',True,socket=False),
    number('threshold','Change threshold',15,minimum=0,maximum=255,step=.5),
    number('blur','Blur',8,minimum=0,maximum=64,step=.5),
    number('feather','Feather',60,minimum=0,maximum=512,step=1),flag('shade_match','Shade match',True,socket=False)),
    (('out','Image','image'),),category='Diffusion',icon='T',uses_checkpoint=True,
    description='Restore unchanged pixels from the first reference. Disable for global restyles or subtle color edits. White mask regions always retain the edited pixels before optional shade matching. Pass through different canvas sizes.')

# Magic Prompt is independent of the DiT adapter stack. It returns editable
# JSON, and the Generate node uses its original, unpatched text encoder.
def expand_prompt(*args,checkpoint):
    from diffusion.ideogram46.magic_prompt import magic_prompt
    refs=[im for im in args[:MAX_REFERENCE_SOCKETS] if im is not None]
    encoder,lora,prompt,width,height,seed,max_new,temperature,top_k,top_p,*options=args[MAX_REFERENCE_SOCKETS:]
    return magic_prompt(encoder,lora,prompt,width,height,seed,max_new,temperature,top_k,top_p,refs,checkpoint,fused=bool(options[0]) if options else True,
        fused_swiglu=bool(options[1]) if len(options)>1 else True,
        cuda_graph=bool(options[2]) if len(options)>2 else True)

NODES['ideogram46_magic_prompt']=replace(utility('Ideogram 4.6 Magic Prompt','Ideogram 4.6',expand_prompt,(
    *(slot(f'image{i}',f'Reference {i}','image',optional=True) for i in range(1,MAX_REFERENCE_SOCKETS+1)),
    slot('encoder','Text Encoder','text_encoder'),
    text('lora','Magic Prompt LoRA','qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors',socket=False,maximum=4096),
    text('prompt','Prompt','A cozy sunlit reading room with a red armchair.',multiline=True,maximum=65536),
    number('width','Width',1024,minimum=256,maximum=8192,step=16),number('height','Height',1024,minimum=256,maximum=8192,step=16),
    number('seed','Magic Prompt seed',42,minimum=0,maximum=2**53-1,step=1),
    number('max_new','Max new tokens',2048,minimum=1,maximum=4096,step=1),
    number('temperature','Temperature',.7,minimum=0,maximum=2,step=.01),
    number('top_k','Top K',20,minimum=0,maximum=1000,step=1),
    number('top_p','Top P',.8,minimum=.01,maximum=1,step=.01),
    flag('fused','Fused projections',True,socket=False),
    flag('fused_swiglu','Fused SwiGLU',True,socket=False),
    flag('cuda_graph','CUDA Graphs',True,socket=False),
    ),(('out','Caption','text'),),category='Diffusion',icon='T',editor='text',uses_checkpoint=True,volatile=True,
    description='Local Magic Prompt with a dedicated Qwen3-VL LoRA and KV cache. Text-to-image uses two calls; edit uses ordered visual references. No network. The LoRA is not applied to DiT conditioning. Compatible performance paths are enabled by default; CUDA capture uses verified replay with an automatic fallback. The Magic Prompt seed can be independent of the image seed.'),
    dynamic_port_pattern=r'^image(?<index>\d+)$',compact_dynamic_ports=True)

# Header-only preflight for the licensed, user-supplied Magic Prompt adapter.
def magic_diagnostic(encoder,lora,*,checkpoint):
    from diffusion.ideogram46.magic_prompt import inspect_magic
    return json.dumps(inspect_magic(encoder,lora,checkpoint),indent=2,ensure_ascii=False)

NODES['ideogram46_magic_diagnostic']=utility('Ideogram 4.6 Adapter Diagnostic','Ideogram 4.6',magic_diagnostic,(
    slot('encoder','Text Encoder','text_encoder'),
    text('lora','Magic Prompt LoRA','qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors',socket=False,maximum=4096),
    ),(('out','Report','text'),),category='Diffusion',icon='T',uses_checkpoint=True,volatile=True,run_target=True,
    description='Header-only Qwen, language head and Magic Prompt adapter compatibility check. No GPU model loaded; no claim of numerical parity.')

# Native web extension; all fields remain available if the extension cannot load.
WEB_MODULES = {"ideogram46_magic_prompt": "performance.js"}
