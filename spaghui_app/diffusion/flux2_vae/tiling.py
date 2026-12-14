"""Memory-bounded overlapping VAE tiles. Full-frame inference remains preferred.
GroupNorm and middle attention are tile-local in this fallback, so results are
not numerically identical to full-frame VAE inference.
"""
import math
import torch

MIB=2**20
GIB=2**30


def workspace(width,height):
    return max(512*MIB,width*height*128*2*5)


def choose_tile(width,height,available,weight_bytes):
    """Return 0 for full-frame, otherwise a pixel tile edge aligned to 32."""
    available=max(0,int(available)-int(weight_bytes))
    if workspace(width,height)<=available:return 0
    if available<workspace(256,256):
        raise ValueError('Flux 2 VAE: insufficient VRAM for a 256px tile; increase the VAE budget.')
    edge=math.isqrt(available//(128*2*5))//32*32
    edge=max(256,min(edge,1024))
    return edge


def available_vram(ref):
    free,total=torch.cuda.mem_get_info(0)
    used=torch.cuda.memory_allocated(0)
    free+=max(0,torch.cuda.memory_reserved(0)-used)
    budget=ref.vram_gib
    if not budget and ref.memory_mode=='dynamic':
        physical=torch.cuda.get_device_properties(0).total_memory/GIB
        budget=max(1.,physical-min(2.,max(.75,physical*.1)))
    if budget:free=min(free,int(budget*GIB)-used)
    return max(0,free-384*MIB)


def tile_plan(length,edge,overlap):
    if length<=edge:return [(0,length)]
    if not 0<overlap<edge:raise ValueError('Invalid overlap.')
    starts=list(range(0,length-edge+1,edge-overlap))
    if starts[-1]!=length-edge:starts.append(length-edge)
    return [(s,s+edge) for s in starts]


def blend_axis(plan,index,scale_num,scale_den):
    a,b=plan[index];size=(b-a)*scale_num//scale_den
    weight=torch.ones(size,dtype=torch.float32)
    if index:
        n=max(0,(plan[index-1][1]-a)*scale_num//scale_den)
        if n:weight[:n]*=torch.arange(1,n+1,dtype=torch.float32)/(n+1)
    if index+1<len(plan):
        n=max(0,(b-plan[index+1][0])*scale_num//scale_den)
        if n:weight[-n:]*=torch.arange(n,0,-1,dtype=torch.float32)/(n+1)
    return weight


def tiled_forward(model,value,*,role,edge,device='cuda:0',dtype=torch.bfloat16,check=lambda:None):
    """CPU accumulation avoids a full-resolution activation or output on CUDA."""
    if role not in ('encoder','decoder'):raise ValueError('Invalid VAE role.')
    if value.ndim!=4 or value.shape[0]!=1:raise ValueError('Expected single BCHW VAE tensor.')
    if edge<256 or edge%32:raise ValueError('Tile edge must be a multiple of 32, >=256.')
    encode=role=='encoder';num,den=(1,8) if encode else (8,1)
    if encode and (value.shape[-2]%8 or value.shape[-1]%8):raise ValueError('Unaligned encoder input.')
    step=edge if encode else edge//8
    overlap=min(128,edge//2) if encode else min(128,edge//2)//8
    h,w=value.shape[-2:];ys=tile_plan(h,step,overlap);xs=tile_plan(w,step,overlap)
    oh,ow=h*num//den,w*num//den
    accum=torch.zeros((1,32 if encode else 3,oh,ow),dtype=torch.float32)
    counts=torch.zeros((1,1,oh,ow),dtype=torch.float32)
    for i,(y0,y1) in enumerate(ys):
        wy=blend_axis(ys,i,num,den)
        for j,(x0,x1) in enumerate(xs):
            check()
            tile=value[...,y0:y1,x0:x1].to(device=device,dtype=dtype)
            out=model(tile).float().cpu();del tile
            if not torch.isfinite(out).all():raise ValueError('VAE tile returned nonfinite values.')
            wx=blend_axis(xs,j,num,den);weight=wy[:,None]*wx[None,:]
            yy,xx=y0*num//den,x0*num//den;hh,ww=weight.shape
            if out.shape!=(*accum.shape[:2],hh,ww):raise ValueError('Unexpected VAE tile output shape.')
            accum[...,yy:yy+hh,xx:xx+ww].add_(out*weight)
            counts[...,yy:yy+hh,xx:xx+ww].add_(weight)
    check()
    if (counts<=0).any():raise RuntimeError('VAE tile coverage incomplete.')
    return accum.div_(counts)
