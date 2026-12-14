"""Native DiffVAE decoder, with full-volume and host-staged halo-tile paths.
Architecture reference: Lightricks/LTX-2 c3a7efb (Apache inference code).
Keyframe-stream decoding is not implemented.
"""
from dataclasses import dataclass
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
import math
import torch
from torch import nn
from torch.nn import functional as F
from .weights import Reader,json_metadata,shape
from .audio_vae import statistics,indices
from .transformer import time_embedding


def neighbors(grid,kernel,start,end,device):
    """Shift windows inward at boundaries, never duplicate border neighbors."""
    t,h,w=grid;kt,kh,kw=kernel
    if any(k<1 or k>n for k,n in zip(kernel,grid)):raise ValueError('Neighborhood kernel exceeds feature grid.')
    q=torch.arange(start,end,device=device);z=q//(h*w);y=q//w%h;x=q%w
    offsets=torch.stack(torch.meshgrid(*(torch.arange(k,device=device) for k in kernel),indexing='ij'),-1).reshape(-1,3)
    bases=torch.stack(((z-kt//2).clamp(0,t-kt),(y-kh//2).clamp(0,h-kh),(x-kw//2).clamp(0,w-kw)),dim=-1)
    coords=bases[:,None,:]+offsets[None]
    return (coords[...,0]*h+coords[...,1])*w+coords[...,2]


def local_attention(q,k,v,grid,kernel,*,chunk=32,check=lambda:None):
    # [B,N,H,D] -> [B*chunk,H,1,D], each query receives exactly its own neighborhood.
    if q.shape!=k.shape or q.shape!=v.shape or q.ndim!=4 or q.shape[1]!=math.prod(grid) or chunk<1:raise ValueError('Invalid neighborhood attention inputs.')
    b,n,heads,dim=q.shape;out=torch.empty_like(q)
    for i in range(0,n,chunk):
        check();j=min(i+chunk,n);ix=neighbors(grid,kernel,i,j,q.device);m=j-i
        qs=q[:,i:j].reshape(b*m,heads,1,dim)
        ks=k[:,ix].permute(0,1,3,2,4).reshape(b*m,heads,ix.shape[1],dim)
        vs=v[:,ix].permute(0,1,3,2,4).reshape_as(ks)
        out[:,i:j]=F.scaled_dot_product_attention(qs,ks,vs).reshape(b,m,heads,dim)
    return out


# Decode-local cache: only the tiny per-axis tables, never dense per-token
# rotations. Bounded and reset even when a decode is interrupted.
_ROPE_CACHE=ContextVar('ltx_video_rope_cache',default=None)


@contextmanager
def rope_cache_scope():
    token=_ROPE_CACHE.set(OrderedDict())
    try:yield
    finally:_ROPE_CACHE.reset(token)


def _cached_rope(key,create):
    cache=_ROPE_CACHE.get()
    if cache is None:return create()
    if key in cache:
        cache.move_to_end(key);return cache[key]
    result=create();cache[key]=result
    if len(cache)>128:cache.popitem(last=False)
    return result


def rope_tables(grid,head_dim,device,origin=(0,0,0)):
    # Absolute per-axis tables are shared across blocks and equal tile origins.
    a=(head_dim//4)//2*2;b=(head_dim-a)//2
    if b%2:a-=2;b=(head_dim-a)//2
    if min(a,b)<0 or a+2*b!=head_dim or any(v%2 for v in (a,b)):raise ValueError('Invalid DiffVAE RoPE head width.')
    def axis(n,d,start):
        def create():
            inv=(10000.**(-torch.arange(0,d,2,dtype=torch.float64)/d)).float().to(device)
            angle=(torch.arange(n,device=device)[:,None]+start)*inv[None]
            return angle.cos(),angle.sin(),d
        return _cached_rope(('axis',str(device),n,d,start),create)
    return tuple(axis(n,d,start) if d else None for n,d,start in zip(grid,(a,b,b),origin))


def rope_rotation_tables(grid,head_dim,device,origin,tables):
    # Pack the four matrix elements on each axis before expanding by token.
    # The fused path avoids separate token-sized gathers of cosine and sine,
    # concatenations of both, negation, and a final token-sized stack.
    result=[]
    for n,start,table in zip(grid,origin,tables):
        if table is None:result.append(None);continue
        c,s,d=table
        result.append(_cached_rope(('matrix',str(device),n,d,start),lambda:torch.stack((c,-s,s,c),-1).unflatten(-1,(2,2))))
    return tuple(result)


def rope_matrix_chunk(grid,tables,offset,count,device):
    _,h,w=grid;ids=torch.arange(offset,offset+count,device=device)
    coords=(ids//(h*w),ids//w%h,ids%w)
    return torch.cat([table[pos] for pos,table in zip(coords,tables) if table is not None],dim=1)[None,:,None].contiguous()


def rope_chunk(grid,tables,offset,count,device):
    _,h,w=grid;ids=torch.arange(offset,offset+count,device=device)
    coords=(ids//(h*w),ids//w%h,ids%w)
    return tuple((table[0][pos][None,:,None],table[1][pos][None,:,None],table[2]) for pos,table in zip(coords,tables) if table is not None)


def apply_axis_rope(x,factors):
    pieces=[];off=0
    for cos,sin,d in factors:
        u=x[...,off:off+d].float().unflatten(-1,(-1,2));p,r=u.unbind(-1)
        pieces.append(torch.stack((p*cos-r*sin,p*sin+r*cos),-1).flatten(-2).to(x.dtype));off+=d
    return torch.cat(pieces,-1)


def rope_matrices(factors):
    """Kitchen's interleaved 2x2 rotations, with global tile coordinates."""
    cos=torch.cat([v[0] for v in factors],-1)
    sin=torch.cat([v[1] for v in factors],-1)
    return torch.stack((cos,-sin,sin,cos),-1).unflatten(-1,(2,2)).contiguous()


def optional_kernel_error(error):
    # Never mask a CUDA execution failure or OOM as an unsupported kernel.
    message=str(error).lower()
    if isinstance(error,torch.cuda.OutOfMemoryError) or any(t in message for t in (
        'illegal memory','device-side assert','launch failure','misaligned address','cuda error','out of memory')):
        return False
    return isinstance(error,NotImplementedError) or type(error).__name__ in (
        'BackendNotFoundError','BackendNotImplementedError','NoCapableBackendError') or (
        isinstance(error,RuntimeError) and any(t in message for t in (
            'not supported','unsupported','not implemented','no available','no suitable','no backend','could not run')))


def kitchen_backend(kitchen,op,kwargs):
    registry=getattr(kitchen,'registry',None)
    if registry is None or not hasattr(registry,'get_capable_backend'):return None
    try:return registry.get_capable_backend(op,kwargs)
    except Exception as e:
        if optional_kernel_error(e):return None
        raise


def axis_rope(x,grid,origin=(0,0,0),offset=0):
    return apply_axis_rope(x,rope_chunk(grid,rope_tables(grid,x.shape[-1],x.device,origin),offset,x.shape[1],x.device))


def norm(reader,p,dim):
    m=nn.RMSNorm(dim,eps=1e-6,device='meta');m.weight=nn.Parameter(reader.get(p+'.weight',(dim,)),False);return m


def fold_gate(reader,p,layer):
    if p not in reader.keys:return
    if not isinstance(layer,nn.Linear):raise ValueError('DiffVAE gate folding requires dense weights.')
    gate=reader.get(p,(layer.out_features,)).float();layer.weight=nn.Parameter((layer.weight.float()*gate[:,None]).to(layer.weight.dtype),False)
    if layer.bias is not None:layer.bias=nn.Parameter((layer.bias.float()*gate).to(layer.bias.dtype),False)


class Neighborhood(nn.Module):
    def __init__(self,r,p,width,head_dim,kernel):
        super().__init__();self.width=width;self.head_dim=head_dim;self.heads=width//head_dim;self.kernel=kernel;self._kitchen_disabled=False;self._rope_disabled=False;self.backend=None;self.rope_backend=None
        if width%head_dim:raise ValueError('DiffVAE width not divisible by head size.')
        self.fused=r.linear(p+'.qkv') if p+'.qkv.weight' in r.keys else None
        self.separate=nn.ModuleList(r.linear(p+'.to_'+k) for k in 'qkv') if self.fused is None else None
        # Keep QKV projections within this block's residency unit, not independent hooks.
        if self.separate is not None:self.separate=nn.Sequential(*self.separate)
        self.out=r.linear(p+'.proj');self.qnorm=norm(r,p+'.q_norm',head_dim);self.knorm=norm(r,p+'.k_norm',head_dim)
    def forward(self,x,grid,chunk,check,origin=(0,0,0),prepare=None,residual=None):
        b,n,_=x.shape
        kitchen=None
        if x.is_cuda:
            try:import comfy_kitchen as kitchen
            except ImportError:pass
        fused_rope=getattr(kitchen,'rms_rope_',None) if not self._rope_disabled else None
        q,k,v=(torch.empty((b,n,self.heads,self.head_dim),device=x.device,dtype=x.dtype) for _ in range(3))
        rows=max(128,min(65536,(64*2**20)//(self.width*8)))
        tables=rope_tables(grid,self.head_dim,x.device,origin)
        qweight=self.qnorm.weight.detach().to(x.dtype);kweight=self.knorm.weight.detach().to(x.dtype)
        rotations=rope_rotation_tables(grid,self.head_dim,x.device,origin,tables) if fused_rope is not None else None
        for i in range(0,n,rows):
            check();j=min(n,i+rows);part=x[:,i:j]
            if prepare is not None:part=prepare(part)
            parts=self.fused(part).chunk(3,-1) if self.fused is not None else tuple(m(part) for m in self.separate)
            qc,kc,vc=(z.reshape(b,j-i,self.heads,self.head_dim) for z in parts)
            if fused_rope is not None:
                # Separate contiguous Q and K storage. Keep the attention
                # score scale in NA rather than folding it into BF16 weights.
                q[:,i:j].copy_(qc);k[:,i:j].copy_(kc)
                matrices=rope_matrix_chunk(grid,rotations,i,j-i,x.device)
                try:
                    for batch in range(b):
                        fused_rope(q[batch:batch+1,i:j],k[batch:batch+1,i:j],matrices,qweight,kweight)
                except Exception as e:
                    if not optional_kernel_error(e):raise
                    self._rope_disabled=True;fused_rope=None
                else:self.rope_backend='comfy_kitchen.rms_rope_'
                del matrices
            if fused_rope is None:
                # Source projections remain intact even if the fused call
                # failed after touching the destination buffers.
                factors=rope_chunk(grid,tables,i,j-i,x.device)
                q[:,i:j]=apply_axis_rope(self.qnorm(qc),factors)
                k[:,i:j]=apply_axis_rope(self.knorm(kc),factors)
                self.rope_backend='PyTorch'
                del factors
            v[:,i:j].copy_(vc)
        del part,parts,qc,kc,vc,tables,rotations
        y=None
        if kitchen is not None and not self._kitchen_disabled and hasattr(kitchen,'na3d'):
            qg,kg,vg=(z.view(b,*grid,self.heads,self.head_dim) for z in (q,k,v))
            kernel=list(self.kernel);causal=[False]*3;scale=self.head_dim**-.5
            try:
                selected=kitchen_backend(kitchen,'na3d',dict(q=qg,k=kg,v=vg,kernel_size=kernel,is_causal=causal,scale=scale))
                # Lock this invocation to the registry-selected backend so
                # the reported name describes the actual dispatched call.
                if selected is not None and hasattr(kitchen.registry,'use_backend'):
                    with kitchen.registry.use_backend(selected):
                        y=kitchen.na3d(qg,kg,vg,kernel,causal,scale)
                else:y=kitchen.na3d(qg,kg,vg,kernel,causal,scale)
            except Exception as e:
                if not optional_kernel_error(e):raise
                self._kitchen_disabled=True
                from studio_log import log
                log.warning('LTX DiffVAE kitchen attention unavailable: %s; using SDPA for this block.',str(e)[:200])
            else:self.backend='comfy_kitchen.na3d'+(' / '+selected if selected else ' / auto')
            del qg,kg,vg
        if y is None:
            self.backend='PyTorch SDPA'
            y=local_attention(q,k,v,grid,self.kernel,chunk=chunk,check=check)
        del q,k,v
        y=y.reshape(b,n,self.width)
        # Stream projection straight into the residual when its storage is
        # owned by the caller. No extra full projected feature volume.
        if residual is None:return self.out(y)
        for i in range(0,n,rows):
            check();j=min(n,i+rows);residual[:,i:j].add_(self.out(y[:,i:j]))
        return residual


class VideoBlock(nn.Module):
    def __init__(self,r,p,width,head_dim,kernel,context_width=None):
        super().__init__();self.n1=norm(r,p+'.norm1',width);self.n2=norm(r,p+'.norm2',width);self.attn=Neighborhood(r,p+'.attn',width,head_dim,kernel)
        self.up=r.linear(p+'.mlp.w_up');self.gate=r.linear(p+'.mlp.w_gate');self.down=r.linear(p+'.mlp.w_down')
        fold_gate(r,p+'.gate_msa',self.attn.out);fold_gate(r,p+'.gate_mlp',self.down)
        self.context=None
        if context_width is not None:
            self.context=r.linear(p+'.context_proj');fold_gate(r,p+'.gate_ctx',self.context)
            if self.context.in_features!=context_width or self.context.out_features!=width:raise ValueError('DiffVAE context width mismatch.')
            self.register_buffer('table',r.get(p+'.scale_shift_table',(7,width)))
    def forward(self,x,grid,chunk,check,context=None,mod=None,origin=(0,0,0),inplace=False):
        if not inplace:x=x.clone()
        if self.context is None:
            scale1=shift1=scale2=shift2=0
        else:
            a,b,_,c,d,_,_=(mod+self.table[None]).unbind(1);scale1=a[:,None];shift1=b[:,None];scale2=c[:,None];shift2=d[:,None]
            # Context projection is pointwise. Keep only a row chunk of its
            # output alive, rather than another complete feature volume.
            rows=max(128,min(65536,(64*2**20)//(x.shape[-1]*8)))
            for i in range(0,x.shape[1],rows):
                check();j=min(i+rows,x.shape[1]);x[:,i:j].add_(self.context(context[:,i:j]))
        # Feed modulation into the QKV row projection itself. No complete
        # normalized/modulated feature volume is allocated for attention.
        x=self.attn(x,grid,chunk,check,origin,prepare=lambda part:self.n1(part)*(1+scale1)+shift1,residual=x)
        # No full expanded MLP intermediate: only bounded rows.
        # Bound expanded MLP buffers by bytes, rather than a fixed row
        # count. Narrow late-stage blocks can process more rows per launch.
        rows=max(128,min(65536,(96*2**20)//(max(self.up.out_features,self.gate.out_features)*x.element_size()*3)))
        for i in range(0,x.shape[1],rows):
            check();z=self.n2(x[:,i:i+rows])*(1+scale2)+shift2
            activated=F.silu(self.gate(z));activated.mul_(self.up(z))
            x[:,i:i+rows].add_(self.down(activated))
            del z,activated
        return x


def shuffle_grid(x,grid,stride,drop=True):
    b,n,c=x.shape;t,h,w=grid;st,sh,sw=stride;p=st*sh*sw
    if n!=t*h*w or c%p:raise ValueError('Invalid DiffVAE pixel shuffle.')
    y=x.reshape(b,t,h,w,c//p,st,sh,sw).permute(0,1,5,2,6,3,7,4).reshape(b,t*st,h*sh,w*sw,c//p)
    if drop and st==2:y=y[:,1:]
    return y.flatten(1,3),tuple(y.shape[1:4])


def shuffle_target(grid,stride,keep_frames=None):
    """Output extent after the causal leading-frame drop and optional tail crop."""
    t,h,w=grid;st,sh,sw=stride;drop=int(st==2)
    frames=t*st-drop
    if keep_frames is not None:frames=min(frames,keep_frames)
    if frames<1:raise ValueError('Invalid DiffVAE shuffle frame extent.')
    return (frames,h*sh,w*sw),drop


def project_shuffle(x,grid,projection,stride,check,*,keep_frames=None):
    """Project temporal strips directly into the cropped destination."""
    from .tiling import require_host_shape
    b,_,_=x.shape;t,h,w=grid;st,sh,sw=stride
    channels=projection.out_features//math.prod(stride)
    target_grid,drop=shuffle_target(grid,stride,keep_frames)
    shape=(b,*target_grid,channels)
    if x.device.type=='cpu':require_host_shape(shape,x.dtype,'shuffle output')
    target=torch.empty(shape,device=x.device,dtype=x.dtype)
    raw_end=drop+target_grid[0]
    frames=max(1,(96*2**20)//max(1,h*w*projection.out_features*x.element_size()*2))
    for i in range(0,(raw_end+st-1)//st,frames):
        check();j=min(t,i+frames)
        lo=max(drop,i*st);hi=min(raw_end,j*st)
        if hi<=lo:continue
        y,g=shuffle_grid(projection(x[:,i*h*w:j*h*w]),(j-i,h,w),stride,drop=False)
        target[:,lo-drop:hi-drop].copy_(y.reshape(b,*g,channels)[:,lo-i*st:hi-i*st])
    return target.flatten(1,3),target_grid


def project_shuffle_host(x,grid,projection,stride,device,cap,check,*,keep_frames=None):
    """Map pointwise upsampling tiles directly to the cropped host output."""
    from .tiling import tile_core,tiles,require_host_shape
    b,_,_,_,_=x.shape;st,sh,sw=stride
    channels=projection.out_features//math.prod(stride)
    target_grid,drop=shuffle_target(grid,stride,keep_frames)
    shape=(b,*target_grid,channels)
    require_host_shape(shape,x.dtype,'shuffle output')
    target=torch.empty(shape,device='cpu',dtype=x.dtype)
    raw_end=drop+target_grid[0]
    for src,dst,_,_,extent in tiles(grid,tile_core(grid,(1,1,1),cap),(1,1,1)):
        start=dst[0].start*st;lo=max(drop,start);hi=min(raw_end,dst[0].stop*st)
        if hi<=lo:continue
        check();part=x[(slice(None),*src)].to(device,copy=True).reshape(b,-1,x.shape[-1])
        y,g=shuffle_grid(projection(part),extent,stride,drop=False)
        out_slices=(slice(lo-drop,hi-drop),slice(dst[1].start*sh,dst[1].stop*sh),slice(dst[2].start*sw,dst[2].stop*sw))
        target[(slice(None),*out_slices)].copy_(y.reshape(b,*g,channels)[:,lo-start:hi-start].cpu())
        del part,y
    return target,target_grid


def patch_pixels(x,p):
    b,c,t,h,w=x.shape
    return x.reshape(b,c,t,h//p,p,w//p,p).permute(0,2,3,5,1,6,4).reshape(b,t*h//p*w//p,c*p*p)


def unpatch_pixels(x,grid,p,c):
    b=x.shape[0];t,h,w=grid
    return x.reshape(b,t,h,w,c,p,p).permute(0,4,1,2,6,3,5).reshape(b,c,t,h*p,w*p)


@dataclass(frozen=True)
class VideoConfig:
    widths:tuple
    depths:tuple
    kernels:tuple
    strides:tuple
    stage5_kernel:tuple
    head_dim:int
    patch:int
    channels:int
    out_channels:int
    stage5_width:int
    steps:int
    time_scale:float
    output_type:str
    @classmethod
    def read(cls,ck,p):
        cfg=json_metadata(ck,'config');vc=cfg.get('vae',cfg);dc=vc.get('decoder',vc)
        # Kernels, output type and time schedule are not inferable from tensors.
        required=('stage_kernels','upsamples','stage5_kernel','default_num_inference_steps','timestep_scale_multiplier')
        if not all(k in dc for k in required) or 'model_output_type' not in vc:raise ValueError('DiffVAE needs explicit decoder metadata (kernels, strides, steps, time scale, output type).')
        keys=set(ck.keys());levels=indices(keys,p+'det_stages.');depths=tuple(len(indices(keys,p+f'det_stages.{i}.')) for i in levels)+(len(indices(keys,p+'diff_blocks.')),)
        strides=tuple(tuple(s) for s,_ in dc['upsamples']);widths=tuple(shape(ck,p+f'det_stages.{i}.0.norm1.weight')[0] for i in levels)+(shape(ck,p+'diff_blocks.0.context_proj.weight')[1],)
        head=shape(ck,p+'diff_blocks.0.attn.q_norm.weight')[0];patch=int(dc.get('patch_size',4));out=int(dc.get('out_channels',3));stage5=shape(ck,p+'conv_in_x_t.weight')[0]
        c=cls(widths,depths,tuple(tuple(k) for k in dc['stage_kernels']),strides,tuple(dc['stage5_kernel']),head,patch,shape(ck,p+'conv_in.weight')[1],out,stage5,int(dc['default_num_inference_steps']),float(dc['timestep_scale_multiplier']),vc['model_output_type'])
        if len(levels)!=4 or len(c.kernels)!=5 or len(strides)!=4 or any(len(s)!=3 or any(v not in (1,2) for v in s) for s in strides) or any(len(k)!=3 or min(k)<1 or any(v%2==0 for v in k) for k in (*c.kernels,c.stage5_kernel)) or c.output_type not in ('v','x0') or c.steps<1 or c.steps>16 or not math.isfinite(c.time_scale) or c.time_scale<=0:raise ValueError('Unsupported DiffVAE configuration.')
        if dc.get('stage_channels',list(widths))!=list(widths) or dc.get('stage_depths',list(depths))!=list(depths) or int(dc.get('head_dim',dc.get('na_head_dim',head)))!=head or int(dc.get('stage5_channels',stage5))!=stage5:raise ValueError('DiffVAE metadata/weights mismatch.')
        if c.scale!=(8,32,32) or c.channels!=128 or c.out_channels!=3:raise ValueError('Not the expected LTX video latent geometry.')
        return c
    @property
    def scale(self):return tuple(math.prod(s[i] for s in self.strides)*(1 if i==0 else self.patch) for i in range(3))
    def padded(self,grid):
        # Replicate a temporal appendix and enforce all neighborhood minima.
        ghost=2*(self.kernels[0][0]//2);m=[grid[0]+ghost,grid[1],grid[2]]
        for axis in range(3):
            stride=1
            for i,k in enumerate((*self.kernels[:-1],self.stage5_kernel)):
                correction=(stride-1 if axis==0 else 0)
                m[axis]=max(m[axis],math.ceil((k[axis]+correction)/stride))
                if i<len(self.strides):stride*=self.strides[i][axis]
        return tuple(m)
    def workspace(self,grid):
        grid=self.padded(grid);peak=0
        for i,(width,s) in enumerate(zip(self.widths,self.strides)):
            peak=max(peak,math.prod(grid)*width*24);grid=tuple(n*v-(1 if axis==0 and v==2 else 0) for axis,(n,v) in enumerate(zip(grid,s)))
        peak=max(peak,math.prod(grid)*(self.stage5_width*24+self.widths[-1]*4))
        return max(512*2**20,peak)


class DiffusionDecoder(nn.Module):
    def __init__(self,r,p,cfg,mean,std):
        super().__init__();self.cfg=cfg;self.register_buffer('mean',mean);self.register_buffer('std',std);self.first=r.linear(p+'conv_in')
        self.det=nn.ModuleList(VideoBlock(r,p+f'det_stages.{i}.{j}',cfg.widths[i],cfg.head_dim,cfg.kernels[i]) for i in range(4) for j in range(cfg.depths[i]))
        self.ups=nn.ModuleList(r.linear(p+f'upsamples.{i}.proj') for i in range(4))
        self.noise_in=r.linear(p+'conv_in_x_t');self.time1=r.linear(p+'t_embedder.mlp.0' if p+'t_embedder.mlp.0.weight' in r.keys else p+'t_embedder.timestep_embedder.linear_1');self.time2=r.linear(p+'t_embedder.mlp.2' if p+'t_embedder.mlp.2.weight' in r.keys else p+'t_embedder.timestep_embedder.linear_2');self.mod=r.linear(p+'shared_adaln.proj')
        self.diff=nn.ModuleList(VideoBlock(r,p+f'diff_blocks.{i}',cfg.stage5_width,cfg.head_dim,cfg.stage5_kernel,cfg.widths[-1]) for i in range(cfg.depths[-1]));self.lastnorm=norm(r,p+'norm_out',cfg.stage5_width);self.last=r.linear(p+'conv_out')
        # Explicitly ignored non-production preview head and keyframe tag (no guided decode in this diagnostic).
        for k in r.keys:
            if k.startswith(p+'coarse_') or k==p+'type_emb':r.used.add(k)
        r.strict(p)
    @rope_cache_scope()
    def forward(self,z,*,seed=0,chunk=32,check=lambda:None):
        from .tiling import require_host_shape
        c=self.cfg;orig=tuple(z.shape[2:]);grid=c.padded(orig);expected=(1+(orig[0]-1)*8,orig[1]*32,orig[2]*32)
        z=z*self.std.to(z).view(1,-1,1,1,1)+self.mean.to(z).view(1,-1,1,1,1)
        # Right spatial edge padding and last-frame replication; crop to original extent.
        z=F.pad(z,(0,grid[2]-orig[2],0,grid[1]-orig[1],0,grid[0]-orig[0]),mode='replicate')
        x=self.first(z.permute(0,2,3,4,1).flatten(1,3));del z
        offset=0
        for i,(up,stride) in enumerate(zip(self.ups,c.strides)):
            for j in range(offset,offset+c.depths[i]):check();x=self.det[j](x,grid,chunk,check,inplace=True)
            offset+=c.depths[i]
            check();x,grid=project_shuffle(x,grid,up,stride,check,keep_frames=max(expected[0],c.stage5_kernel[0]) if i==len(c.strides)-1 else None)
        keep=min(grid[0],max(expected[0],c.stage5_kernel[0]));context=x.reshape(x.shape[0],*grid,-1)[:,:keep].flatten(1,3).contiguous();del x
        grid=(keep,grid[1],grid[2]);check();gen=torch.Generator(device='cpu').manual_seed(seed)
        # Draw one global noise field, shared by the full and tiled paths.
        pixel_shape=(context.shape[0],c.out_channels,grid[0],grid[1]*c.patch,grid[2]*c.patch)
        require_host_shape(pixel_shape,context.dtype,'noise field')
        pixels=torch.randn(pixel_shape,generator=gen,device='cpu',dtype=context.dtype).to(context.device)
        for i in range(c.steps):
            check();t=1-i/c.steps;x=self.noise_in(patch_pixels(pixels,c.patch));ts=torch.full((x.shape[0],),t*c.time_scale,device=x.device)
            mod=self.mod(F.silu(self.time2(F.silu(self.time1(time_embedding(ts,self.time1.in_features,x.dtype)))))).reshape(x.shape[0],7,c.stage5_width)
            for block in self.diff:check();x=block(x,grid,chunk,check,context,mod,inplace=True)
            out=unpatch_pixels(self.last(self.lastnorm(x)),grid,c.patch,c.out_channels);del x
            if c.output_type=='x0':pixels=(out if i+1==c.steps else (pixels.float()-(pixels.float()-out.float())/(t*c.steps)).to(out.dtype))
            else:pixels=(pixels.float()-out.float()/c.steps).to(out.dtype)
        return pixels[:,:,:expected[0],:expected[1],:expected[2]].contiguous()


    @rope_cache_scope()
    def forward_tiled(self,z,*,device,max_tokens,seed=0,chunk=32,check=lambda:None,available_workspace=None):
        from .tiling import map_volume,tile_core,tiles,require_host_shape,require_host_bytes
        c=self.cfg;z=z.cpu();orig=tuple(z.shape[2:]);grid=c.padded(orig)
        expected=(1+(orig[0]-1)*8,orig[1]*32,orig[2]*32)
        z=z*self.std.cpu().to(z).view(1,-1,1,1,1)+self.mean.cpu().to(z).view(1,-1,1,1,1)
        z=F.pad(z,(0,grid[2]-orig[2],0,grid[1]-orig[1],0,grid[0]-orig[0]),mode='replicate')
        caps=(max_tokens,)*5 if isinstance(max_tokens,int) else tuple(max_tokens)
        if len(caps)!=5 or min(caps)<1:raise ValueError('Invalid DiffVAE stage token caps.')
        from studio_log import log
        from time import perf_counter
        def point(x,module,width,cap):
            return map_volume(x,lambda y,g,o,ctx:module(y),width,device,cap,check=check)
        x=point(z.permute(0,2,3,4,1),self.first,c.widths[0],caps[0]);del z
        offset=0
        for i,(up,stride) in enumerate(zip(self.ups,c.strides)):
            start=perf_counter();cap=caps[i];on_device=math.prod(grid)<=cap
            if on_device:
                # Small/early stages fit completely: transfer once, run all
                # blocks plus the shuffle on GPU, then return to host.
                x=x.flatten(1,3).to(device)
                for j in range(offset,offset+c.depths[i]):
                    check();x=self.det[j](x,grid,chunk,check,inplace=True)
                check();x,grid=project_shuffle(x,grid,up,stride,check,keep_frames=max(expected[0],c.stage5_kernel[0]) if i==len(c.strides)-1 else None)
                x=x.reshape(x.shape[0],*grid,-1)
            else:
                if x.device.type!='cpu':require_host_bytes(x.numel()*x.element_size(),'stage download')
                x=x.cpu()
                for j in range(offset,offset+c.depths[i]):
                    block=self.det[j]
                    x=map_volume(x,lambda y,g,o,ctx:block(y,g,chunk,check,origin=o,inplace=True),c.widths[i],device,cap,c.kernels[i],check=check)
                check();x,grid=project_shuffle_host(x,grid,up,stride,device,cap,check,keep_frames=max(expected[0],c.stage5_kernel[0]) if i==len(c.strides)-1 else None)
            offset+=c.depths[i]
            log.debug('LTX DiffVAE · stage %d · %s · %.2fs',i+1,'device' if on_device else 'tiles',perf_counter()-start)
        keep=min(grid[0],max(expected[0],c.stage5_kernel[0]));context=x[:,:keep].contiguous();del x
        grid=(keep,grid[1],grid[2]);check()
        pixel_shape=(context.shape[0],c.out_channels,grid[0],grid[1]*c.patch,grid[2]*c.patch)
        require_host_shape(pixel_shape,context.dtype,'noise field')
        pixels=torch.randn(pixel_shape,generator=torch.Generator(device='cpu').manual_seed(seed),dtype=context.dtype)
        # A complete final stage can stay on device even if an earlier
        # shuffle required tiling. Keep the same global CPU noise draw.
        if math.prod(grid)<=caps[4]:
            context=context.flatten(1,3).to(device);pixels=pixels.to(device)
            for i in range(c.steps):
                check();t=1-i/c.steps;x=self.noise_in(patch_pixels(pixels,c.patch))
                ts=torch.full((x.shape[0],),t*c.time_scale,device=device)
                mod=self.mod(F.silu(self.time2(F.silu(self.time1(time_embedding(ts,self.time1.in_features,x.dtype)))))).reshape(x.shape[0],7,c.stage5_width)
                for block in self.diff:check();x=block(x,grid,chunk,check,context,mod,inplace=True)
                out=unpatch_pixels(self.last(self.lastnorm(x)),grid,c.patch,c.out_channels);del x
                if c.output_type=='x0':pixels=(out if i+1==c.steps else (pixels.float()-(pixels.float()-out.float())/(t*c.steps)).to(out.dtype))
                else:pixels=(pixels.float()-out.float()/c.steps).to(out.dtype)
            return pixels[:,:,:expected[0],:expected[1],:expected[2]].contiguous().cpu()
        core=tile_core(grid,c.stage5_kernel,caps[4]);extents=[tile[-1] for tile in tiles(grid,core,c.stage5_kernel)]
        # Context is immutable across all final blocks and denoising steps.
        # Retain it on device only when both the largest halo tile and the
        # whole context fit together. Otherwise preserve RC10 host staging.
        if torch.device(device).type=='cuda' and available_workspace is not None:
            from .tiling import can_retain_context
            already_here=context.device==torch.device(device)
            free=available_workspace()
            if can_retain_context(context,max(math.prod(v) for v in extents),c.stage5_width,free,already_here=already_here):
                context=context.to(device)
            else:
                if context.device.type!='cpu':require_host_bytes(context.numel()*context.element_size(),'context download')
                context=context.cpu()
        else:
            if context.device.type!='cpu':require_host_bytes(context.numel()*context.element_size(),'context download')
            context=context.cpu()
        log.debug('LTX DiffVAE · final context · %s · %.0f MiB',context.device,context.numel()*context.element_size()/2**20)
        log.debug('LTX DiffVAE · final stage · %d tiles/block · halo overhead %.1f%%',len(extents),100*(sum(math.prod(v) for v in extents)/math.prod(grid)-1))
        for i in range(c.steps):
            check();t=1-i/c.steps
            require_host_bytes(pixels.numel()*pixels.element_size(),'patched noise')
            x=point(patch_pixels(pixels,c.patch).reshape(context.shape[0],*grid,-1),self.noise_in,c.stage5_width,caps[4])
            ts=torch.full((x.shape[0],),t*c.time_scale,device=device)
            mod=self.mod(F.silu(self.time2(F.silu(self.time1(time_embedding(ts,self.time1.in_features,x.dtype)))))).reshape(x.shape[0],7,c.stage5_width)
            start=perf_counter()
            for block in self.diff:
                x=map_volume(x,lambda y,g,o,ctx:block(y,g,chunk,check,ctx,mod,origin=o,inplace=True),c.stage5_width,device,caps[4],c.stage5_kernel,context=context,check=check)
            log.debug('LTX DiffVAE · final stage %d/%d · %.2fs · %s',i+1,c.steps,perf_counter()-start,', '.join(sorted({block.attn.backend or 'unknown' for block in self.diff})))
            out=point(x,lambda y:self.last(self.lastnorm(y)),c.out_channels*c.patch**2,caps[4]);del x
            require_host_bytes(out.numel()*out.element_size(),'unpatched pixels')
            out=unpatch_pixels(out.flatten(1,3),grid,c.patch,c.out_channels)
            if c.output_type=='x0':pixels=(out if i+1==c.steps else (pixels.float()-(pixels.float()-out.float())/(t*c.steps)).to(out.dtype))
            else:pixels=(pixels.float()-out.float()/c.steps).to(out.dtype)
        return pixels[:,:,:expected[0],:expected[1],:expected[2]].contiguous()


def load_video_decoder(ck,prefix,check=lambda:None):
    r=Reader(ck);r.check=check;p=prefix+'decoder.';c=VideoConfig.read(ck,p);mean,std=statistics(r,prefix+'per_channel_statistics.',c.channels)
    return DiffusionDecoder(r,p,c,mean,std)
