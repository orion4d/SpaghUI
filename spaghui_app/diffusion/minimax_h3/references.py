"""Image-reference conditioning for native Ref2VA (not temporal anchors).

Reference images precede the target in rotary time. Their spatial grid is
independent of target resolution. Reference rows remain fixed across sampling.
"""
from dataclasses import dataclass
import math
import torch
from .guides import VISUAL_GUIDE_TIME
from .packing import video_to_rows

@dataclass(frozen=True)
class ImageReference:
    height: int  # latent pixels
    width: int
    rows: torch.Tensor


def prepare_image_references(latents, seed):
    refs=[]
    rng=torch.Generator(device='cpu').manual_seed(seed)
    for z in latents:
        if (not isinstance(z,torch.Tensor) or z.ndim!=5 or tuple(z.shape[:3])!=(1,24,1)
                or min(z.shape[-2:])<2 or any(n%2 for n in z.shape[-2:])
                or not z.is_floating_point() or not torch.isfinite(z).all()):
            raise ValueError('Expected finite image reference latent [1,24,1,H,W], with even H,W.')
        rows=video_to_rows(z.detach().float().cpu())
        noise=torch.randn(rows.shape,generator=rng)
        rows=rows*VISUAL_GUIDE_TIME+noise*(1-VISUAL_GUIDE_TIME)
        refs.append(ImageReference(z.shape[-2],z.shape[-1],rows))
    if not 1<=len(refs)<=9:
        raise ValueError('Ref2VA needs one to nine image references.')
    return tuple(refs)


def image_reference_positions(target, text_count, references):
    if not 1<=len(references)<=9:
        raise ValueError('Expected one to nine references.')
    positions=[]
    for i,ref in enumerate(references):
        h,w=ref.height,ref.width
        if min(h,w)<2 or h%2 or w%2 or tuple(ref.rows.shape)!=(h*w//4,96):
            raise ValueError('Invalid image reference row geometry.')
        scale=math.sqrt(h*w)
        def axis(n):
            return 16*(1-n/scale)+torch.arange(n//2,device=target.device,dtype=torch.float64)*64/scale
        y,x=torch.meshgrid(axis(h),axis(w),indexing='ij')
        p=torch.stack((torch.full_like(y,text_count+i),y,x),dim=-1).reshape(-1,3)
        positions.append(p.to(target))
    shifted=target[text_count:].clone()
    shifted[:,0]+=len(references)
    return torch.cat((target[:text_count],*positions,shifted))
