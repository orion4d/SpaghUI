"""Canonical token layouts: patch row, patch column, channel (channel fastest)."""
from dataclasses import dataclass
import math
import torch

TAPS = tuple(range(0, 34, 3)) + (35,)
MAX_TEXT = 2048
MAX_REF = 20480
IMAGE_OFFSET = 65536

@dataclass(frozen=True)
class Geometry:
    width: int
    height: int
    def __post_init__(self):
        w,h = self.width,self.height
        # Utility number fields with a step other than 1 arrive as floats.
        # Accept integral floats, but never silently round fractional dimensions.
        if (any(type(v) not in (int, float) or not math.isfinite(v) or v != int(v) for v in (w,h))
            or min(w,h)<256 or max(w,h)>8192 or w%16 or h%16
            or w*h>4096**2 or max(w,h)>6*min(w,h)):
            raise ValueError(f'Ideogram: invalid dimensions {w!r} × {h!r}; expected multiples of 16, 256–8192, area <=4096², ratio <=6:1.')
        object.__setattr__(self, 'width', int(w))
        object.__setattr__(self, 'height', int(h))
    @property
    def grid(self): return self.height//16,self.width//16
    @property
    def tokens(self): return self.grid[0]*self.grid[1]

def patch(z, size=2):
    if z.ndim!=4 or min(z.shape)<1 or size not in (2,4): raise ValueError('Expected BCHW latent and patch size 2 or 4.')
    b,c,h,w=z.shape
    if h%size or w%size: raise ValueError('Latent is not patch aligned.')
    return z.reshape(b,c,h//size,size,w//size,size).permute(0,2,4,3,5,1).reshape(b,h//size*w//size,c*size**2)

def unpatch(z, grid, size=2):
    h,w=grid
    if z.ndim!=3 or z.shape[1]!=h*w or z.shape[-1]%size**2: raise ValueError('Incompatible token shape.')
    b,_,d=z.shape
    return z.reshape(b,h,w,size,size,d//size**2).permute(0,5,1,3,2,4).reshape(b,d//size**2,h*size,w*size)

def grid_positions(grid, offset, device=None):
    h,w=grid
    y,x=torch.meshgrid(torch.arange(h,device=device),torch.arange(w,device=device),indexing='ij')
    return torch.stack((torch.zeros_like(y),y,x),-1).reshape(-1,3)+offset

def positions(text_count, reference_grids, output_grid, device=None):
    if not 1<=text_count<=MAX_TEXT: raise ValueError('Invalid text token count.')
    if any(h<1 or w<1 or h*w>16384 for h,w in reference_grids) or sum(h*w for h,w in reference_grids)>MAX_REF:
        raise ValueError('Reference token budget exceeded.')
    chunks=[torch.arange(text_count,device=device)[:,None].expand(-1,3)]
    start=text_count
    for h,w in reference_grids:
        chunks.append(grid_positions((h,w),start,device));start+=max(h,w)+1
    if start>=IMAGE_OFFSET: raise ValueError('Reference position range collides with output.')
    return torch.cat(chunks+[grid_positions(output_grid,IMAGE_OFFSET,device)])

def text_features(states):
    """States are post-block outputs, not the pre-block HF hidden_states indices."""
    values=[states[i] for i in TAPS]
    if any(v.ndim!=3 or v.shape!=values[0].shape for v in values): raise ValueError('Qwen tap shape mismatch.')
    return torch.stack(values,dim=-1).flatten(-2)
