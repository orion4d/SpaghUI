"""Bounded DiffVAE feature execution. Tiles carry a per-block halo, not a
separate denoising trajectory. The global feature grid lives on the host;
only the active tile and model unit need device memory. No seam blending.
"""
from itertools import product
from functools import lru_cache
from math import prod
import torch

MIB=2**20


@lru_cache(maxsize=256)
def tile_core(grid,kernel,max_tokens):
    if len(grid)!=3 or len(kernel)!=3 or any(k<1 or k>n for k,n in zip(kernel,grid)) or max_tokens<1:
        raise ValueError('Invalid DiffVAE tile geometry or budget.')
    if prod(kernel)>max_tokens:
        raise ValueError('DiffVAE budget cannot hold even the smallest halo tile. Raise VRAM budget.')
    if prod(grid)<=max_tokens:return grid
    # Evaluate balanced partitions (including the old power-of-two splits).
    # The cost is the actual sum of all halo-expanded tile volumes, not
    # merely the largest tile. This avoids unnecessary splits and repeated
    # expensive neighborhood attention at tile boundaries.
    def axis_options(n,k):
        sizes={1,n};i=1
        while i<=n:
            q=(n-1)//i;sizes.add(q+1)
            if q==0:break
            i=(n-1)//q+1
        c=n
        while c>1:
            c=(c+1)//2;sizes.add(c)
        result=[]
        for c in sorted(sizes):
            lens=[max(0,min(min(n,s+c)-1-k//2,n-k))+k-max(0,min(s-k//2,n-k)) for s in range(0,n,c)]
            result.append((c,max(lens),sum(lens),len(lens)))
        return result
    best=None
    for a,b,c in product(*(axis_options(n,k) for n,k in zip(grid,kernel))):
        if a[1]*b[1]*c[1]>max_tokens:continue
        core=(a[0],b[0],c[0])
        score=(a[2]*b[2]*c[2],a[3]*b[3]*c[3],-c[0],-b[0],-a[0])
        if best is None or score<best[0]:best=(score,core)
    return best[1]


def tiles(grid,core,kernel):
    for start in product(*(range(0,n,c) for n,c in zip(grid,core))):
        stop=tuple(min(n,s+c) for n,s,c in zip(grid,start,core))
        # Union of the exact shifted windows of all core queries. The
        # old k-1 halo on both sides repeated up to twice the useful halo.
        lo=tuple(max(0,min(s-k//2,n-k)) for n,s,k in zip(grid,start,kernel))
        hi=tuple(max(0,min(e-1-k//2,n-k))+k for n,e,k in zip(grid,stop,kernel))
        src=tuple(slice(a,b) for a,b in zip(lo,hi))
        dst=tuple(slice(a,b) for a,b in zip(start,stop))
        inner=tuple(slice(a-l,b-l) for a,b,l in zip(start,stop,lo))
        yield src,dst,inner,lo,tuple(b-a for a,b in zip(lo,hi))


def can_retain_context(context,largest_tile,width,available,*,already_here=False):
    """Reserve independent space for a worst-case halo tile and immutable context.

    `available` excludes weight reserve and includes reusable allocator blocks.
    Four attention buffers (Q/K/V/result), tile input, context slice, and
    additional feature-width temporaries are covered by eight feature buffers
    and two context buffers in the actual dtype; keep a separate 1.5 GiB fixed safety margin. CPU
    staging remains the default if the device has insufficient headroom.
    """
    if largest_tile<1 or width<1 or available<0:return False
    unit=context.element_size()
    # Eight working feature buffers + two context-width buffers, in the
    # actual dtype, plus fixed chunk/allocator headroom.
    scratch=largest_tile*context.shape[0]*unit*(8*width+2*context.shape[-1])+1536*MIB
    extra=0 if already_here else context.numel()*unit
    return scratch+extra<=available


def map_volume(x,operation,out_channels,device,max_tokens,kernel=(1,1,1),*,context=None,check=lambda:None):
    """x: CPU [B,T,H,W,C]; immutable context may already be on the active device.
    operation returns flattened tile output.
    Core windows have the same neighbors as their global-grid equivalents.
    Checkpoints are invoked even on CPU and at every transfer boundary.
    """
    if x.ndim!=5 or x.device.type!='cpu' or (context is not None and (context.shape[:4]!=x.shape[:4] or (context.device.type!='cpu' and context.device!=torch.device(device)))):
        raise ValueError('DiffVAE tiled feature storage must be CPU with matching host/device context.')
    grid=tuple(x.shape[1:4]);core=tile_core(grid,kernel,max_tokens)
    check();require_host_shape((*x.shape[:4],out_channels),x.dtype,'feature output')
    out=torch.empty((*x.shape[:4],out_channels),dtype=x.dtype,device='cpu')
    for src,dst,inner,origin,extent in tiles(grid,core,kernel):
        check();z=x[(slice(None),*src)].contiguous().flatten(1,3).to(device,copy=True)
        c=None if context is None else context[(slice(None),*src)].contiguous().flatten(1,3).to(device)
        y=operation(z,extent,origin,c)
        if y.shape!=(x.shape[0],prod(extent),out_channels):raise ValueError('Unexpected DiffVAE tile output.')
        out[(slice(None),*dst)]=y.reshape(x.shape[0],*extent,out_channels)[(slice(None),*inner)].to('cpu')
        del z,c,y
    check();return out



def require_host_bytes(size, label):
    """Check only the next large CPU allocation against live available RAM.

    Already-live volumes are accounted for by the OS, not counted again.
    Small allocations need no separate system-memory query.
    """
    if size < 64*MIB:return
    import psutil
    available=psutil.virtual_memory().available
    if size+256*MIB>available:
        raise ValueError(f'DiffVAE {label}: needs {size/MIB:.0f} MiB of additional RAM; {available/MIB:.0f} MiB currently available (256 MiB headroom).')


def require_host_shape(shape,dtype,label):
    require_host_bytes(prod(shape)*torch.empty((),dtype=dtype,device='cpu').element_size(),label)
