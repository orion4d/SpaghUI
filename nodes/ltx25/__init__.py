"""Native LTX-2.5 AV graph nodes."""
from diffusion.extensions import register
from diffusion.ltx25.backend import backend
from diffusion.ltx25.weights import DISTRIBUTION
from utility_fields import slot, text, number, utility, choice

register('ltx25', backend)
NODES = {}

from diffusion.ltx25 import graph as ltx_graph
from diffusion.values import COMPONENT_FOLDERS
COMPONENT_FOLDERS.setdefault(ltx_graph.UPSCALER_KIND,'latent_upscale_models')

NODES['ltx25_text_encode']=utility('LTX-2.5 Text Encode','Models',ltx_graph.text_encode,(
    slot('encoder','Text Encoder','text_encoder'),text('prompt','Prompt','A small orange cat meows.',multiline=True,maximum=20000),
), (('out','Conditioning','conditioning'),),category='Diffusion',editor='text',icon='T',volatile=True,uses_checkpoint=True,
    description='Native Gemma 4 text tower with dual AV projections. CPU-only bounded prompt cache; no prompt rewriting.')

NODES['ltx25_load_upscaler']=utility('Load LTX Latent Upscaler','Models',ltx_graph.upscaler_loader,(
    text('path','Model',DISTRIBUTION['upscaler'][1],socket=False,maximum=4096),
    number('vram_budget','VRAM budget (GiB)',0,minimum=0,maximum=512,step=.5),
    number('ram_budget','RAM budget (GiB)',0,minimum=0,maximum=1024,step=.5),
    choice('memory_mode','Memory mode','dynamic',(('dynamic','Dynamic VRAM'),('resident','Full GPU'))),
), (('out','Latent Upscaler',ltx_graph.UPSCALER_KIND),),category='Diffusion',editor='checkpoint',icon='▰',volatile=True,uses_checkpoint=True,
    description='Select a local native integer spatial x2 checkpoint. No download.')


def _latent_direct(video,audio,width,height,frames,fps,*,checkpoint):
    return ltx_graph.make_request(video,audio,width,height,frames,fps,'direct',(),(),checkpoint)
def _latent_t2va(video,audio,width,height,frames,fps,*,checkpoint):
    return ltx_graph.make_request(video,audio,width,height,frames,fps,'t2va',(),(),checkpoint)
def _latent_i2va(first,video,audio,width,height,frames,fps,first_strength,finish_strength,*,checkpoint):
    return ltx_graph.make_request(video,audio,width,height,frames,fps,'i2va',(first,),(first_strength,finish_strength),checkpoint)
def _latent_fl2va(first,last,video,audio,width,height,frames,fps,first_strength,last_strength,*,checkpoint):
    return ltx_graph.make_request(video,audio,width,height,frames,fps,'fl2va',(first,last),(first_strength,last_strength),checkpoint)

for _mode,_fn in (('direct',_latent_direct),('t2va',_latent_t2va),('i2va',_latent_i2va),('fl2va',_latent_fl2va)):
    _two=_mode in ('t2va','i2va');_multiple=64 if _two else 32
    _images=(slot('first','First Image','image',optional=True),) if _mode in ('i2va','fl2va') else ()
    if _mode=='fl2va':_images+=(slot('last','Last Image','image',optional=True),)
    _strengths=(number('first_strength','First guide strength',.7,minimum=0,maximum=1,step=.01),number('finish_strength','Second-pass guide strength',1.,minimum=0,maximum=1,step=.01)) if _mode=='i2va' else (number('first_strength','First guide strength',.7,minimum=0,maximum=1,step=.01),number('last_strength','Last guide strength',.7,minimum=0,maximum=1,step=.01)) if _mode=='fl2va' else ()
    NODES['ltx25_av_latent_'+_mode]=utility('LTX-2.5 AV Latent · '+_mode.upper(),'Models',_fn,_images+(
        slot('video','Video VAE','vae'),slot('audio','Audio VAE','vae'),
        number('width','Width',1024 if _two else 640,minimum=_multiple,maximum=8192,step=_multiple),
        number('height','Height',640 if _two else 384,minimum=_multiple,maximum=8192,step=_multiple),
        number('frames','Frames',49,minimum=9 if _mode=='fl2va' else 1,maximum=2049,step=8),number('fps','FPS',24,minimum=1,maximum=120),
    )+_strengths,(('out','AV Latent','latent'),('fps','FPS','number')),category='Diffusion',icon='T',volatile=True,uses_checkpoint=True,
    description='LTX '+_mode.upper()+' geometry and guide request. No automatic resizing of requested dimensions or mode fallback.')

NODES['ltx25_av_sampler']=utility('LTX-2.5 AV Sampler','Models',ltx_graph.sample,(
    slot('dit','Diffusion Model','diffusion_model'),slot('latent','AV Latent','latent'),slot('conditioning','Conditioning','conditioning',lazy=True),
    slot('upscaler','Latent Upscaler',ltx_graph.UPSCALER_KIND),
    number('seed','Seed',12345,minimum=0,maximum=2**53-1,step=1),number('finish_seed','Second-pass seed',42,minimum=0,maximum=2**53-1,step=1),
), (('out','AV Latent','latent'),),category='Diffusion',icon='T',volatile=True,uses_checkpoint=True,
    description='Distilled two-pass LTX AV sampler, 8 + x2 + 3 steps. The AV Latent request selects T2VA or I2VA. No negative prompt or hidden fallback.')

NODES['ltx25_av_decode']=utility('LTX-2.5 AV Decode','Models',ltx_graph.decode,(
    slot('video','Video VAE','vae'),slot('audio','Audio VAE','vae'),slot('latent','AV Latent','latent'),
    number('decode_seed','Decoder noise seed',0,minimum=0,maximum=2**53-1,step=1),
    choice('decode_policy','Video decode','auto',(('auto','Automatic'),('full','Full volume'),('tiled','Host-staged tiles'))),
), (('frames','Frames','image'),('audio','Audio','audio'),('fps','FPS','number')),category='Diffusion',icon='T',volatile=True,uses_checkpoint=True,
    description='Native LTX video diffusion VAE and audio VAE/BWE. Outputs CPU frames, audio and FPS. Connect Build Video to export.')


def _sample_direct(dit,latent,conditioning,seed,*,checkpoint):
    return ltx_graph.sample(dit,latent,conditioning,None,seed,42,checkpoint=checkpoint)

NODES['ltx25_av_sampler_direct']=utility('LTX-2.5 AV Sampler · Direct','Models',_sample_direct,(
    slot('dit','Diffusion Model','diffusion_model'),slot('latent','AV Latent','latent'),
    slot('conditioning','Conditioning','conditioning',lazy=True),
    number('seed','Seed',12345,minimum=0,maximum=2**53-1,step=1),
), (('out','AV Latent','latent'),),category='Diffusion',icon='T',volatile=True,uses_checkpoint=True,
    description='Single-pass AV sampling, with the direct T2VA or FL2VA profile defined by the connected latent. No upscaler or second-pass seed.')
