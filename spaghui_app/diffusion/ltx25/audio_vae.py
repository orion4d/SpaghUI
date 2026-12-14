"""Native LTX audio synthesis, using PyTorch operations and checkpoint geometry.
Architecture reference: Lightricks/LTX-2 c3a7efb (Apache inference code).
No reference runtime is imported. BWE is required for the LTX-2.5 profile.
"""
from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F
from .weights import Reader, json_metadata, shape


def indices(keys,prefix):
    found=sorted({int(k[len(prefix):].split('.')[0]) for k in keys if k.startswith(prefix) and k[len(prefix):].split('.')[0].isdigit()})
    if found!=list(range(len(found))):raise ValueError(f'Non-contiguous modules: {prefix}')
    return found


class TensorBank(nn.Module):
    """Dense weights in a single residency unit; no random initialization."""
    def __init__(self,reader,prefix,dtype=None):
        super().__init__();self.names={};self.prefix=prefix
        for key in sorted(k for k in reader.keys if k.startswith(prefix)):
            x=reader.get(key)
            if not x.is_floating_point():raise ValueError(f'Expected dense VAE tensor: {key}')
            name=f'w{len(self.names)}';self.names[key[len(prefix):]]=name
            self.register_buffer(name,x.to(dtype=dtype) if dtype else x)
        if not self.names:raise ValueError(f'No weights at {prefix}')
        self.used=set()
    def has(self,k):return k in self.names
    def w(self,k,optional=False):
        if k not in self.names:
            if optional:return None
            raise ValueError(f'Missing {self.prefix}{k}')
        self.used.add(k);return getattr(self,self.names[k])
    def finish(self,ignore=()):
        unused=set(self.names)-self.used-set(ignore)
        if unused:raise ValueError(f'{self.prefix}: unused tensors {sorted(unused)[:12]}')
    def conv(self,x,p,*,axis=None,dilation=1,stride=1,transpose=False):
        if self.has(p+'.conv.weight'):p+='.conv'
        w=self.w(p+'.weight');b=self.w(p+'.bias',True)
        x=x.to(w.dtype)
        if w.ndim==4:
            h,k=(s-1 for s in w.shape[-2:]);pad=(k//2,k-k//2,h//2,h-h//2)
            if axis=='height':pad=(k//2,k-k//2,h,0)
            elif axis in ('width','width-compatibility'):pad=(k,0,h//2,h-h//2)
            return F.conv2d(F.pad(x,pad),w,b)
        if w.ndim!=3:raise ValueError(f'Unsupported convolution {p}')
        if transpose:return F.conv_transpose1d(x,w,b,stride=stride,padding=(w.shape[-1]-stride)//2)
        return F.conv1d(x,w,b,padding=(w.shape[-1]-1)*dilation//2,dilation=dilation)


def statistics(reader,prefix,count):
    mean=reader.get(prefix+'mean-of-means').flatten();std=reader.get(prefix+'std-of-means').flatten()
    if mean.numel()!=count or std.numel()!=count or not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std<=0).any():raise ValueError('Invalid LTX latent statistics.')
    return mean,std


@dataclass(frozen=True)
class AudioClock:
    channels:int
    bins:int
    sample_rate:int
    hop:int
    downsample:int
    causal:bool
    @property
    def rate(self):return self.sample_rate/(self.hop*self.downsample)


def audio_config(ck,prefix):
    cfg=json_metadata(ck,'config');ac=cfg.get('audio_vae',{});params=ac.get('model',{}).get('params',{});dd=params.get('ddconfig',{});prep=ac.get('preprocessing',{});stft=prep.get('stft',{});mel=prep.get('mel',{})
    channels=int(dd.get('z_channels',8));bins=int(dd.get('mel_bins') or mel.get('n_mel_channels') or ac.get('variables',{}).get('mel_bins') or 64)
    levels=indices(set(ck.keys()),prefix+'decoder.up.');factor=2**(len(levels)-1) if levels else 0
    if factor!=4 or bins%factor:raise ValueError('Expected LTX audio VAE with 4x downsampling.')
    clock=AudioClock(channels,bins//factor,int(params.get('sampling_rate',16000)),int(stft.get('hop_length',160)),factor,bool(stft.get('causal',True)))
    if min(clock.channels,clock.bins,clock.sample_rate,clock.hop)<=0:raise ValueError('Invalid audio clock.')
    return dd,clock,cfg.get('vocoder',{})


class AudioDecoder(nn.Module):
    def __init__(self,reader,prefix,dd,clock):
        super().__init__();self.bank=TensorBank(reader,prefix+'decoder.');self.clock=clock
        self.axis=dd.get('causality_axis','height');self.norm_kind=dd.get('norm_type','pixel');self.out_channels=int(dd.get('out_ch',2))
        if self.axis not in (None,'height','width','width-compatibility') or self.norm_kind not in ('pixel','group'):raise ValueError('Unknown audio VAE normalization/causality.')
        if self.axis is not None and self.norm_kind=='group':raise ValueError('Causal group normalization unsupported.')
        mean,std=statistics(reader,prefix+'per_channel_statistics.',clock.channels*clock.bins)
        self.register_buffer('mean',mean);self.register_buffer('std',std)
        self.levels=indices(self.bank.names,'up.')
    def norm(self,x,p):
        if self.norm_kind=='group':return F.group_norm(x,32,self.bank.w(p+'.weight'),self.bank.w(p+'.bias'),1e-6)
        return x*torch.rsqrt(x.square().mean(1,keepdim=True)+1e-6)
    def residual(self,x,p):
        b=self.bank;y=b.conv(F.silu(self.norm(x,p+'.norm1')),p+'.conv1',axis=self.axis)
        y=b.conv(F.silu(self.norm(y,p+'.norm2')),p+'.conv2',axis=self.axis)
        for shortcut in ('nin_shortcut','conv_shortcut'):
            name=p+'.'+shortcut
            if b.has(name+'.weight') or b.has(name+'.conv.weight'):x=b.conv(x,name,axis=self.axis);break
        return x+y
    def attn(self,x,p,check):
        b=self.bank;y=self.norm(x,p+'.norm');q,k,v=(b.conv(y,p+'.'+s).flatten(2).transpose(1,2).unsqueeze(1) for s in ('q','k','v'))
        out=torch.empty_like(q)
        for i in range(0,q.shape[2],128):
            check();out[:,:,i:i+128]=F.scaled_dot_product_attention(q[:,:,i:i+128],k,v)
        return x+b.conv(out.squeeze(1).transpose(1,2).reshape_as(x),p+'.proj_out')
    def forward(self,latent,check=lambda:None):
        c=self.clock;b=self.bank;b.used.clear()
        if latent.ndim!=4 or latent.shape[1]!=c.channels or latent.shape[-1]!=c.bins:raise ValueError('Audio latent geometry mismatch.')
        z=latent.transpose(1,2).flatten(2);z=z*self.std.to(z)+self.mean.to(z)
        z=z.reshape(latent.shape[0],latent.shape[2],c.channels,c.bins).transpose(1,2)
        x=b.conv(z,'conv_in',axis=self.axis)
        x=self.residual(x,'mid.block_1')
        if b.has('mid.attn_1.q.weight'):x=self.attn(x,'mid.attn_1',check)
        x=self.residual(x,'mid.block_2')
        for level in reversed(self.levels):
            p=f'up.{level}.';blocks=indices(b.names,p+'block.');attn=indices(b.names,p+'attn.')
            if not blocks or (attn and attn!=blocks):raise ValueError('Invalid audio decoder stage.')
            for i in blocks:
                check();x=self.residual(x,p+f'block.{i}')
                if attn:x=self.attn(x,p+f'attn.{i}',check)
            if level:
                x=b.conv(F.interpolate(x,scale_factor=2,mode='nearest'),p+'upsample.conv',axis=self.axis)
                if self.axis=='height':x=x[:,:,1:]
                elif self.axis=='width':x=x[:,:,:,1:]
        x=b.conv(F.silu(self.norm(x,'norm_out')),'conv_out',axis=self.axis)
        target_t=max(1,latent.shape[2]*c.downsample-(c.downsample-1 if self.axis is not None else 0));target_f=c.bins*c.downsample
        if x.shape[1]!=self.out_channels:raise ValueError('Wrong number of audio channels.')
        x=x[:,:,:target_t,:target_f];x=F.pad(x,(0,target_f-x.shape[3],0,target_t-x.shape[2]));b.finish();return x


def alias_free(x,b,p):
    """Use stored anti-alias filters, preserving their trained precision."""
    filt=b.w(p+'.upsample.filter').to(x);ratio=2;k=filt.shape[-1];pad=k//ratio-1
    y=F.conv_transpose1d(F.pad(x,(pad,pad),mode='replicate'),filt.expand(x.shape[1],1,-1),stride=ratio,groups=x.shape[1])*ratio
    left=pad*ratio+(k-ratio)//2;right=pad*ratio+(k-ratio+1)//2;y=y[...,left:y.shape[-1]-right]
    alpha=b.w(p+'.act.alpha').reshape(1,-1,1).to(y).exp();beta=b.w(p+'.act.beta').reshape(1,-1,1).to(y).exp()
    y=y+torch.sin(y*alpha).square()/(beta+1e-9)
    filt=b.w(p+'.downsample.lowpass.filter').to(y);k=filt.shape[-1]
    y=F.conv1d(F.pad(y,(k//2-int(k%2==0),k//2),mode='replicate'),filt.expand(y.shape[1],1,-1),stride=2,groups=y.shape[1])
    if y.shape!=x.shape:raise ValueError('Anti-aliased activation changed geometry.')
    return y


class Vocoder(nn.Module):
    def __init__(self,reader,prefix,cfg,final=True):
        super().__init__();self.bank=TensorBank(reader,prefix,torch.float32);self.cfg=cfg;self.final=final
        if cfg.get('resblock')!='AMP1' or cfg.get('activation')!='snakebeta':raise ValueError('LTX-2.5 requires AMP1/SnakeBeta vocoder metadata.')
        self.rates=tuple(int(x) for x in cfg['upsample_rates']);self.dilations=cfg['resblock_dilation_sizes'];self.n=len(self.dilations)
        if not self.rates or min(self.rates)<1 or not self.n:raise ValueError('Invalid vocoder rates/dilations.')
        if indices(self.bank.names,'ups.')!=list(range(len(self.rates))) or indices(self.bank.names,'resblocks.')!=list(range(self.n*len(self.rates))):raise ValueError('Vocoder metadata/weights mismatch.')
    def forward(self,mel,check=lambda:None):
        b=self.bank;b.used.clear();x=b.conv(mel.float().transpose(2,3).flatten(1,2),'conv_pre')
        for i,rate in enumerate(self.rates):
            check();x=b.conv(x,f'ups.{i}',stride=rate,transpose=True);total=None
            for j,dilations in enumerate(self.dilations):
                y=x;p=f'resblocks.{i*self.n+j}'
                for k,d in enumerate(dilations):
                    check();z=alias_free(y,b,f'{p}.acts1.{k}');z=b.conv(z,f'{p}.convs1.{k}',dilation=int(d));z=alias_free(z,b,f'{p}.acts2.{k}');y=y+b.conv(z,f'{p}.convs2.{k}')
                total=y if total is None else total+y
            x=total/self.n
        x=b.conv(alias_free(x,b,'act_post'),'conv_post');b.finish()
        return (x.tanh() if self.cfg.get('use_tanh_at_final',True) else x.clamp(-1,1)) if self.final else x


class BandwidthExtension(nn.Module):
    def __init__(self,reader,cfg):
        super().__init__();base=cfg['vocoder'];bwe=cfg['bwe'];self.low=Vocoder(reader,'vocoder.vocoder.',base);self.high=Vocoder(reader,'vocoder.bwe_generator.',bwe,False)
        self.spectral=TensorBank(reader,'vocoder.mel_stft.',torch.float32)
        self.input_rate=int(bwe['input_sampling_rate']);self.output_rate=int(bwe['output_sampling_rate']);self.hop=int(bwe['hop_length']);self.nfft=int(bwe['n_fft'])
        if min(self.input_rate,self.hop,self.nfft)<1 or self.output_rate%self.input_rate or self.nfft<self.hop or math.prod(self.high.rates)!=self.hop*(self.output_rate//self.input_rate):raise ValueError('Invalid BWE timebase.')
    def forward(self,mel,check=lambda:None):
        x=self.low(mel,check);length=x.shape[-1];ratio=self.output_rate//self.input_rate;x=F.pad(x,(0,(-length)%self.hop));b,c,n=x.shape
        s=self.spectral;s.used.clear();basis=s.w('stft_fn.forward_basis');filters=s.w('mel_basis');s.w('stft_fn.inverse_basis',True)
        spec=F.conv1d(F.pad(x.reshape(b*c,1,n),(self.nfft-self.hop,0)),basis,stride=self.hop);real,imag=spec.chunk(2,dim=1);m=(filters@(real.square()+imag.square()).sqrt()).clamp_min(1e-5).log();s.finish()
        residual=self.high(m.reshape(b,c,m.shape[-2],m.shape[-1]).transpose(2,3),check)
        width=math.ceil(6/.99);grid=(torch.arange(2*width*ratio+1,device=x.device,dtype=x.dtype)/ratio-width)*.99
        filt=(torch.sinc(grid)*torch.cos(grid.clamp(-6,6)*math.pi/12).square()*.99/ratio).view(1,1,-1)
        skip=F.conv_transpose1d(F.pad(x,(width,width),mode='replicate'),filt.expand(c,1,-1),stride=ratio,groups=c)*ratio
        skip=skip[...,2*width*ratio:2*width*ratio+n*ratio]
        if residual.shape!=skip.shape:raise ValueError(f'BWE output shape {residual.shape} != {skip.shape}')
        return (skip+residual).clamp(-1,1)[...,:length*ratio]


def load_audio_decoder(ck,prefix,check=lambda:None):
    dd,clock,cfg=audio_config(ck,prefix);reader=Reader(ck);reader.check=check
    return AudioDecoder(reader,prefix,dd,clock),clock,cfg


def load_vocoder(ck,cfg,check=lambda:None):
    if not isinstance(cfg.get('bwe'),dict) or not isinstance(cfg.get('vocoder'),dict):raise ValueError('Missing LTX-2.5 bandwidth-extension vocoder configuration.')
    r=Reader(ck);r.check=check;model=BandwidthExtension(r,cfg);r.strict('vocoder.');return model


def align_waveform(waveform,rate,geometry):
    if waveform.ndim!=2 or waveform.shape[0] not in (1,2) or not torch.isfinite(waveform).all():raise ValueError('Invalid waveform.')
    target=round(geometry.duration*rate);delta=target-waveform.shape[-1]
    if abs(delta)>math.ceil(rate/geometry.fps):raise ValueError(f'Audio duration mismatch: {delta} samples; exceeds one frame.')
    return (F.pad(waveform,(0,delta)) if delta>0 else waveform[...,:target]),delta
