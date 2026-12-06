"""Native Ref2VA video/audio reference geometry, separate from endpoint guides.
A reference contributes immutable rows and occupies time before the target.
Video and its optional soundtrack share an origin; standalone audio has its own.
"""
from dataclasses import dataclass
import math
import torch
from .packing import video_to_rows, audio_to_rows
from .guides import VISUAL_GUIDE_TIME

@dataclass(frozen=True)
class MediaReference:
    kind: str
    visual: torch.Tensor | None = None  # normalized RGB B,C,T,H,W
    audio: torch.Tensor | None = None   # stereo 32 kHz B,C,L

@dataclass(frozen=True)
class LatentReference:
    kind: str
    video_shape: tuple | None
    video_rows: torch.Tensor | None
    audio_rows: torch.Tensor | None


def validate_media(items):
    if not items or len(items)>12: raise ValueError('Expected 1..12 reference items.')
    if any(sum(r.kind==kind for r in items)>limit for kind,limit in (('image',9),('video',3),('audio',3))):
        raise ValueError('Maximum nine images, three videos and three standalone audio references.')
    for r in items:
        if r.kind not in ('image','video','audio') or (r.visual is None)!=(r.kind=='audio') or (r.kind=='audio' and r.audio is None) or (r.kind=='image' and r.audio is not None):
            raise ValueError('Invalid reference kind or media pairing.')
        x=r.visual
        if x is not None:
            if x.ndim!=5 or x.shape[:2]!=(1,3) or min(x.shape[-2:])<32 or any(n%32 for n in x.shape[-2:]) or not x.is_floating_point() or not torch.isfinite(x).all() or x.min()<0 or x.max()>1:
                raise ValueError('Expected finite aligned RGB reference.')
            t=x.shape[2]
            if (r.kind=='image' and t!=1) or (r.kind=='video' and (t<5 or t%17!=5 or t>345)):
                raise ValueError('Video reference needs 5+17*k frames at 24 FPS (max 345).')
        a=r.audio
        if a is not None and (a.ndim!=3 or a.shape[:2]!=(1,2) or not 1<=a.shape[-1]<=480000 or not a.is_floating_point() or not torch.isfinite(a).all() or a.abs().max()>1.00001):
            raise ValueError('Expected finite stereo 32 kHz reference audio, max 15 seconds.')
    if sum(r.visual.shape[2] for r in items if r.kind=='video')>15*24:
        raise ValueError('Reference videos must total at most 15 seconds.')
    if sum(r.audio.shape[-1] for r in items if r.kind=='audio')>15*32000:
        raise ValueError('Standalone reference audios must total at most 15 seconds.')


def prepare_media_latents(items, video_latents, audio_latents, seed):
    if len(items)!=len(video_latents) or len(items)!=len(audio_latents): raise ValueError('Reference count mismatch.')
    for item,z,a in zip(items,video_latents,audio_latents):
        if (z is None)!=(item.visual is None) or (a is None)!=(item.audio is None): raise ValueError('Missing reference latent.')
    return prepare_clean_media(tuple((item.kind,z,a) for item,z,a in zip(items,video_latents,audio_latents)),seed)


def prepare_clean_media(items, seed):
    """Pack already encoded CPU references with seed-specific visual noise."""
    rng=torch.Generator(device='cpu').manual_seed(seed)
    result=[]
    for kind,z,a in items:
        vr=ar=None
        if z is not None:
            if not torch.isfinite(z).all(): raise ValueError('Nonfinite visual reference.')
            vr=video_to_rows(z.detach().float().cpu())
            vr=vr*VISUAL_GUIDE_TIME+torch.randn(vr.shape,generator=rng)*(1-VISUAL_GUIDE_TIME)
        if a is not None:
            if not torch.isfinite(a).all(): raise ValueError('Nonfinite audio reference.')
            ar=audio_to_rows(a.detach().float().cpu())  # audio conditioning is clean
        result.append(LatentReference(kind,tuple(z.shape) if z is not None else None,vr,ar))
    return tuple(result)


def reference_layout(target, nt, refs):
    """Return packed positions and ordered (modality, rows) reference segments."""
    cursor=float(nt); segments=[]; positions=[]
    def spatial(h,w):
        area=math.sqrt(h*w)
        return [16*(1-n/area)+torch.arange(n//2,device=target.device,dtype=torch.float64)*64/area for n in (h,w)]
    # target video has last row at rightmost spatial coordinate, first at left.
    low=float(target[nt:,2].min()); high=float(target[nt:,2].max())
    for ref in refs:
        span=0.; ar=ref.audio_rows; vr=ref.video_rows
        if vr is not None:
            _,_,t,h,w=ref.video_shape
            ys,xs=spatial(h,w)
            if vr.shape!=(t*h*w//4,96): raise ValueError('Invalid reference video rows.')
        if ar is not None:
            if ar.ndim!=2 or ar.shape[1]!=32 or len(ar)%2 or not len(ar): raise ValueError('Invalid reference audio rows.')
            n=len(ar)//2; p=target.new_zeros((2,n,3)); p[:,:,0]=torch.arange(n,device=target.device)+cursor
            p[0,:,2]=xs[0] if vr is not None else low; p[1,:,2]=xs[-1] if vr is not None else high
            positions.append(p.reshape(-1,3)); segments.append(('audio',ar)); span=float(n)
        if vr is not None:
            frame=torch.arange(t,device=target.device,dtype=torch.int64)
            phase=frame%5
            starts=17*(frame//5)+torch.where(phase==0,0,1+4*(phase-1))
            p=torch.stack(torch.meshgrid(cursor+starts.double()*40/24,ys,xs,indexing='ij'),dim=-1).reshape(-1,3)
            positions.append(p.to(target)); segments.append(('video',vr))
            duration=1. if ref.kind=='image' else (17*(t//5)+ (0 if t%5==0 else 1+4*(t%5-1)))*40/24
            span=max(span,duration)
        cursor+=span
    shifted=target[nt:].clone(); shifted[:,0]+=cursor-nt
    return torch.cat((target[:nt],*positions,shifted)),segments


def video_pairs(visual):
    """2 FPS Qwen temporal pairs; repeat the final sample if necessary."""
    frames=visual[0,:,::12].permute(1,2,3,0)
    times=[i/2 for i in range(len(frames))]
    if len(frames)%2:
        frames=torch.cat((frames,frames[-1:])); times.append(times[-1])
    return [(frames[i:i+2],(times[i]+times[i+1])/2) for i in range(0,len(frames),2)]
