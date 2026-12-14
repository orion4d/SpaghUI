"""Image guide preparation and the causal LTX video encoder.

This path implements the single-frame encoder contract. It does not import the
reference implementation. Encoder stage geometry is validated against metadata
and tensor shapes. References: Lightricks/LTX-2 c3a7efb, Apache inference code;
ComfyUI reference workflows (numeric/protocol comparison only).
"""
from dataclasses import dataclass
from math import prod,isfinite
import torch
from torch import nn
from torch.nn import functional as F
from .weights import Reader,json_metadata,shape
from .audio_vae import statistics,indices
from .video_vae import patch_pixels


def pixel_norm(x):
    return x*torch.rsqrt(x.float().square().mean(1,keepdim=True)+1e-6).to(x.dtype)


class CausalConv(nn.Module):
    def __init__(self,r,p,stride=(1,1,1),padding='zeros'):
        super().__init__();self.stride=tuple(stride);self.padding=padding
        key=p+'.conv' if p+'.conv.weight' in r.keys else p
        w=r.get(key+'.weight');b=r.get(key+'.bias') if key+'.bias' in r.keys else None
        if w.ndim!=5 or not w.is_floating_point() or any(v%2!=1 for v in w.shape[2:]) or (b is not None and b.shape!=(w.shape[0],)):
            raise ValueError(f'Unsupported LTX encoder convolution {key}.')
        self.register_buffer('weight',w);self.register_buffer('bias',b)
        self.in_channels=w.shape[1];self.out_channels=w.shape[0]
    def forward(self,x):
        w=self.weight;kt,kh,kw=w.shape[2:];x=x.to(w.dtype)
        if kt>1:x=torch.cat((x[:,:,:1].expand(-1,-1,kt-1,-1,-1),x),2)
        if self.padding=='zeros':return F.conv3d(x,w,self.bias,stride=self.stride,padding=(0,kh//2,kw//2))
        x=F.pad(x,(kw//2,kw//2,kh//2,kh//2,0,0),mode=self.padding)
        return F.conv3d(x,w,self.bias,stride=self.stride)


class EncoderResidual(nn.Module):
    def __init__(self,r,p,width,padding):
        super().__init__();self.first=CausalConv(r,p+'.conv1',padding=padding);self.last=CausalConv(r,p+'.conv2',padding=padding)
        if (self.first.in_channels,self.first.out_channels,self.last.in_channels,self.last.out_channels)!=(width,)*4:
            raise ValueError('LTX encoder residual width mismatch.')
    def forward(self,x):return x+self.last(F.silu(pixel_norm(self.first(F.silu(pixel_norm(x))))))


class EncoderStack(nn.Module):
    def __init__(self,r,p,width,depth,padding):
        super().__init__();actual=indices(r.keys,p+'.res_blocks.')
        if len(actual)!=depth or depth<1:raise ValueError('LTX encoder residual depth mismatch.')
        self.layers=nn.ModuleList(EncoderResidual(r,p+f'.res_blocks.{i}',width,padding) for i in actual)
    def forward(self,x,check=lambda:None):
        for layer in self.layers:check();x=layer(x)
        return x


def space_to_depth(x,stride):
    b,c,t,h,w=x.shape;st,sh,sw=stride
    if t%st or h%sh or w%sw:raise ValueError('LTX encoder grid not divisible by downsample stride.')
    return x.reshape(b,c,t//st,st,h//sh,sh,w//sw,sw).permute(0,1,3,5,7,2,4,6).reshape(b,c*st*sh*sw,t//st,h//sh,w//sw)


class EncoderDownsample(nn.Module):
    def __init__(self,r,p,width,out,stride,padding):
        super().__init__();self.stride=stride;self.out=out;self.conv=CausalConv(r,p+'.conv',padding=padding)
        factor=prod(stride)
        if (width*factor)%out or out%factor or self.conv.in_channels!=width or self.conv.out_channels!=out//factor:
            raise ValueError('LTX encoder downsample width mismatch.')
    def forward(self,x,check=lambda:None):
        if self.stride[0]==2:x=torch.cat((x[:,:,:1],x),2)
        a=space_to_depth(x,self.stride);skip=a.reshape(a.shape[0],self.out,-1,*a.shape[2:]).mean(2);del a
        check();return skip+space_to_depth(self.conv(x),self.stride)


class ImageEncoder(nn.Module):
    def __init__(self,r,p,config,mean,std):
        super().__init__();self.register_buffer('mean',mean);self.register_buffer('std',std)
        if config.get('dims',3)!=3 or config.get('in_channels',3)!=3 or config.get('norm_layer','pixel_norm')!='pixel_norm':
            raise ValueError('Unsupported LTX image encoder configuration.')
        self.patch=int(config.get('patch_size',4));self.logvar=config.get('latent_log_var','constant')
        padding=config.get('spatial_padding_mode','zeros');blocks=config.get('blocks',config.get('encoder_blocks'))
        if self.patch!=4 or padding not in ('zeros','reflect','replicate') or self.logvar not in ('constant','uniform','per_channel','none') or not blocks:
            raise ValueError('Unsupported LTX image encoder metadata.')
        self.first=CausalConv(r,p+'conv_in',padding=padding);width=self.first.out_channels;self.max_width=width
        if self.first.in_channels!=3*self.patch**2:raise ValueError('LTX encoder patch projection mismatch.')
        self.stages=nn.ModuleList();scale=[1,self.patch,self.patch]
        if len(indices(r.keys,p+'down_blocks.'))!=len(blocks):raise ValueError('LTX encoder stage count mismatch.')
        for i,(name,settings) in enumerate(blocks):
            settings={'num_layers':settings} if isinstance(settings,int) else settings
            prefix=p+f'down_blocks.{i}'
            if name=='res_x':self.stages.append(EncoderStack(r,prefix,width,int(settings['num_layers']),padding))
            else:
                stride={'compress_space_res':(1,2,2),'compress_time_res':(2,1,1),'compress_all_res':(2,2,2)}.get(name)
                if stride is None:raise ValueError(f'Unsupported LTX image encoder stage {name}.')
                out=width*int(settings.get('multiplier',2))
                self.stages.append(EncoderDownsample(r,prefix,width,out,stride,padding));width=out;scale=[a*b for a,b in zip(scale,stride)]
            self.max_width=max(self.max_width,width)
        self.last=CausalConv(r,p+'conv_out',padding=padding)
        expected={'constant':129,'uniform':129,'per_channel':256,'none':128}[self.logvar]
        if tuple(scale)!=(8,32,32) or self.last.in_channels!=width or self.last.out_channels!=expected:raise ValueError('LTX image encoder does not match the 128-channel video latent profile.')
        r.strict(p)
    def forward(self,image,check=lambda:None):
        if image.ndim!=5 or image.shape[:3]!=(1,3,1) or image.shape[-1]%32 or image.shape[-2]%32:
            raise ValueError('Expected a single RGB frame with dimensions divisible by 32.')
        h,w=image.shape[-2:];x=patch_pixels(image,self.patch).transpose(1,2).reshape(1,3*self.patch**2,1,h//self.patch,w//self.patch)
        x=self.first(x)
        for stage in self.stages:check();x=stage(x,check)
        x=self.last(F.silu(pixel_norm(x)))[:,:128]
        return ((x-self.mean.to(x).reshape(1,-1,1,1,1))/self.std.to(x).reshape(1,-1,1,1,1)).contiguous()


def load_image_encoder(ck,prefix,check=lambda:None):
    r=Reader(ck);r.check=check;config=json_metadata(ck,'config');vc=config.get('vae',config);ec=vc.get('encoder',{})
    mean,std=statistics(r,prefix+'per_channel_statistics.',128)
    return ImageEncoder(r,prefix+'encoder.',ec,mean,std).eval().requires_grad_(False)


def compress_image(image,check=lambda:None,crf=18):
    """One H.264 frame, using the existing FFmpeg installation, no new dependency."""
    from PIL import Image
    import shutil,subprocess,tempfile
    from pathlib import Path
    if not isinstance(image,Image.Image):raise ValueError('LTX image guide requires one image.')
    if not 0<=crf<=51:raise ValueError('Invalid LTX CRF.')
    image=image.convert('RGB')
    if crf==0:return image
    w,h=image.size;w-=w%2;h-=h%2
    if min(w,h)<2:raise ValueError('LTX image guide is too small.')
    ffmpeg=shutil.which('ffmpeg')
    if ffmpeg is None:raise ValueError('LTX image guide CRF 18 requires FFmpeg on PATH.')
    def execute(args):
        with error.open('wb') as stream:
            process=subprocess.Popen([ffmpeg,'-nostdin','-hide_banner','-loglevel','error','-y',*args],stdout=subprocess.DEVNULL,stderr=stream,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            try:
                while True:
                    check()
                    try:code=process.wait(timeout=.2);break
                    except subprocess.TimeoutExpired:pass
            finally:
                if process.poll() is None:process.kill();process.wait()
        if code:raise ValueError('LTX guide FFmpeg failed: '+error.read_text(errors='replace')[-2048:])
    with tempfile.TemporaryDirectory(prefix='spagh-ltx-guide-') as tmp:
        root=Path(tmp);src=root/'in.png';vid=root/'one.mp4';dst=root/'out.png';error=root/'ffmpeg.log'
        image.crop((0,0,w,h)).save(src)
        execute(['-framerate','1','-i',str(src),'-frames:v','1','-c:v','libx264','-preset','veryfast','-crf',str(crf),'-pix_fmt','yuv420p',str(vid)])
        execute(['-i',str(vid),'-frames:v','1','-pix_fmt','rgb24',str(dst)])
        with Image.open(dst) as decoded:return decoded.convert('RGB').copy()


def guide_pixels(image,g):
    import numpy as np
    from PIL import Image
    if not isinstance(image,Image.Image):raise ValueError('Expected one LTX guide image.')
    x=torch.from_numpy(np.array(image.convert('RGB'),copy=True)).float().permute(2,0,1)[None]/255
    h,w=x.shape[-2:];ratio=(g.width/g.height)/(w/h)
    if ratio>1:
        cut=round((h-h/ratio)/2);x=x[:,:,cut:h-cut]
    elif ratio<1:
        cut=round((w-w*ratio)/2);x=x[:,:,:,cut:w-cut]
    if min(x.shape[-2:])<1:raise ValueError('Guide aspect ratio is too extreme.')
    return (F.interpolate(x,size=(g.height,g.width),mode='bilinear',align_corners=False)*2-1).unsqueeze(2)


@torch.inference_mode()
def encode_guide(manifest,image,g,budget,mode,check):
    from .weights import opened
    from .runtime import check_identity,stage_model,free_bytes,MIB
    check_identity(manifest)
    with opened(manifest.path,'video') as (ck,p):model=load_image_encoder(ck,p,check)
    workspace=max(384*MIB,g.height*g.width//16*model.max_width*16)
    if free_bytes(budget)<workspace:raise ValueError('LTX guide encoder needs more VRAM. Raise budget or reduce dimensions.')
    with stage_model(model,'ltx25.video.encoder',budget,workspace,mode,check):
        result=model(guide_pixels(image,g).to('cuda:0',model.first.weight.dtype),check).cpu()
    del model;check_identity(manifest)
    if result.shape!=(1,128,1,g.height//32,g.width//32) or not torch.isfinite(result).all():raise ValueError('Invalid LTX image latent.')
    return result


@dataclass(frozen=True)
class Guide:
    latent: torch.Tensor
    frame: int
    strength: float

    def validate(self,g):
        if self.latent.shape!=(1,128,1,g.height//32,g.width//32) or not self.latent.is_floating_point() or not torch.isfinite(self.latent).all():raise ValueError('Guide latent shape or values invalid.')
        if self.frame not in (0,g.frames-1) or not isfinite(self.strength) or not 0<=self.strength<=1:raise ValueError('Invalid LTX guide frame or strength.')


def first_frame_anchor(clean,guide,g):
    guide.validate(g)
    if guide.frame!=0:raise ValueError('I2VA guide must be the first image.')
    if clean.shape!=g.video_shape:raise ValueError('I2VA latent geometry mismatch.')
    base=clean.clone();base[:,:,:1]=guide.latent.to(base)
    mask=torch.ones((1,1,base.shape[2],1,1),dtype=torch.float32,device=base.device);mask[:,:,:1]=1-guide.strength
    return base,mask


def append_guides(clean,g,guides):
    if clean.shape!=g.video_shape or len(guides)!=2 or g.frames<9 or tuple(v.frame for v in guides)!=(0,g.frames-1):
        raise ValueError('FL2VA requires separate first and last image guides and at least 9 frames.')
    for guide in guides:guide.validate(g)
    frames=[clean]+[v.latent.to(clean) for v in guides]
    mask=torch.ones((1,1,clean.shape[2]+2,1,1),device=clean.device,dtype=torch.float32)
    for i,guide in enumerate(guides):mask[:,:,clean.shape[2]+i]=1-guide.strength
    return torch.cat(frames,2),mask


def guide_bounds(bounds,g,frames):
    if not frames:return bounds
    n=g.video_shape[3]*g.video_shape[4];out=[]
    for endpoint,base in enumerate(bounds):
        extra=[]
        for frame in frames:
            if frame not in (0,g.frames-1):raise ValueError('Invalid LTX guide time.')
            v=base[:,:n].clone();v[...,0]=(frame+endpoint)/g.fps;extra.append(v)
        out.append(torch.cat((base,*extra),dim=1))
    return tuple(out)


class GuideBias:
    """Log weights across generated/guide query-key groups, constructed per chunk."""
    def __init__(self,generated,tokens_per_frame,strengths):
        self.generated=generated;self.tokens_per_frame=tokens_per_frame;self.strengths=tuple(strengths)
        self.total=generated+tokens_per_frame*len(strengths)
    def for_chunk(self,start,stop,device,dtype):
        weights=torch.tensor(self.strengths,device=device,dtype=torch.float32).repeat_interleave(self.tokens_per_frame)
        log=torch.where(weights>0,weights.clamp_min(torch.finfo(torch.float32).tiny).log(),torch.finfo(dtype).min).to(dtype)
        bias=torch.zeros((1,1,stop-start,self.total),device=device,dtype=dtype)
        n=max(0,min(stop,self.generated)-start)
        if n:bias[:,:,:n,self.generated:]=log[None,None,None,:]
        if stop>self.generated:
            offset=max(start,self.generated)-self.generated
            bias[:,:,n:,:self.generated]=log[offset:offset+stop-max(start,self.generated)][None,None,:,None]
        return bias


def masked_input(x,clean,mask):
    return (x.float()*mask+clean.float()*(1-mask)).to(x.dtype)


def masked_velocity(x,model_x,velocity,clean,mask,sigma):
    if not 0<sigma<=1:raise ValueError('Invalid sigma for LTX mask.')
    x0=(model_x.float()-sigma*velocity.float())*mask+clean.float()*(1-mask)
    return ((x.float()-x0)/sigma).to(x.dtype)
