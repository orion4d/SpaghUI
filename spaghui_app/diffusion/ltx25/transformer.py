"""Full text-conditioned LTX AV velocity path (direct T2VA diagnostic).

Native operations, no ComfyUI/LTX-Core runtime. Guides and decode are separate
future stages. Model structure derived from the published tensor contract.
"""
from dataclasses import dataclass, replace
from math import ceil, log
import re
import torch
from torch import nn
from torch.nn import functional as F
from .weights import Reader, json_metadata, shape, identify
from .model import AVBlock, Attention, FeedForward, Stream, rms, rope_frequencies, token_affine
from .values import patch_video, patch_audio, unpatch_video, unpatch_audio


def indices(keys,prefix):
    found=sorted({int(m.group(1)) for k in keys if (m:=re.match(re.escape(prefix)+r'(\d+)\.',k))})
    if not found or found!=list(range(len(found))):raise ValueError(f'Invalid block indices in {prefix}.')
    return found


@dataclass(frozen=True)
class AVConfig:
    video_heads:int=32
    audio_heads:int=32
    video_max:tuple=(20,2048,2048)
    audio_max:tuple=(20,)
    middle:bool=True
    theta:float=10000.
    timestep_scale:float=1000.
    cross_scale:float=1.
    connector_video_heads:int=30
    connector_audio_heads:int=30
    connector_max:tuple=(4096,)
    connector_min:int=1024
    norm_eps:float=1e-6

    @classmethod
    def from_checkpoint(cls,ck):
        c=json_metadata(ck,'config').get('transformer',{})
        if c.get('rope_type','split')!='split' or c.get('norm_eps',1e-6)!=1e-6:
            raise ValueError('Unsupported LTX transformer RoPE or normalization.')
        # The Comfy split checkpoint's V2 projections already map to the
        # modality widths. A further caption projection needs its own path.
        if c.get('caption_proj_before_connector') is False:
            raise ValueError('Caption projection after connector is outside the LTX-2.5 dual projection profile.')
        role,p=identify(ck.keys())
        if role!='dit':raise ValueError('Expected LTX AV transformer checkpoint.')
        keys=set(ck.keys())
        # Gates explicitly encode the number of attention heads. Validate
        # metadata against the actual matrices instead of guessing divisors.
        def heads(name,key,default):
            gate=p+key+'.to_gate_logits.weight'
            n=shape(ck,gate)[0] if gate in keys else None
            value=c.get(name,n if n is not None else default)
            if type(value) is not int or value<=0 or (n is not None and value!=n):raise ValueError(f'Inconsistent LTX {name}: {value!r} vs gate {n!r}.')
            return value
        vheads=heads('connector_num_attention_heads','video_embeddings_connector.transformer_1d_blocks.0.attn1',30)
        aheads=heads('audio_connector_num_attention_heads','audio_embeddings_connector.transformer_1d_blocks.0.attn1',vheads)
        blocks=indices(keys,p+'transformer_blocks.')
        if 'num_layers' in c and c['num_layers']!=len(blocks):raise ValueError('LTX metadata block count mismatch.')
        return cls(video_heads=heads('num_attention_heads','transformer_blocks.0.attn1',32),audio_heads=heads('audio_num_attention_heads','transformer_blocks.0.audio_attn1',32),
                   video_max=tuple(c.get('positional_embedding_max_pos',[20,2048,2048])),audio_max=tuple(c.get('audio_positional_embedding_max_pos',[20])),
                   middle=c.get('use_middle_indices_grid',True),theta=c.get('positional_embedding_theta',10000.),
                   timestep_scale=c.get('timestep_scale_multiplier',1000.),cross_scale=c.get('av_ca_timestep_scale_multiplier',1.),
                   connector_video_heads=vheads,connector_audio_heads=aheads,
                   connector_max=tuple(c.get('connector_positional_embedding_max_pos',[4096])))


def position_bounds(g,device='cpu',audio_causal=True,audio_factor=4):
    """Physical interval endpoints, preserving the short causal first frame."""
    _,_,t,h,w=g.video_shape
    grid=torch.stack(torch.meshgrid(*(torch.arange(n,device=device,dtype=torch.float32) for n in (t,h,w)),indexing='ij'),-1).reshape(1,-1,3)
    scales=grid.new_tensor([8,32,32]);start=grid*scales;end=(grid+1)*scales
    start[...,0]=(start[...,0]-7).clamp_min(0)/g.fps;end[...,0]=(end[...,0]-7).clamp_min(0)/g.fps
    idx=torch.arange(g.audio_shape[2]+1,device=device,dtype=torch.float32)
    if audio_causal:idx=(idx-(audio_factor-1)/audio_factor).clamp_min(0)
    idx=idx/g.audio_rate
    return (start,end),(idx[:-1].reshape(1,-1,1),idx[1:].reshape(1,-1,1))


class ConnectorBlock(nn.Module):
    def __init__(self,r,p,heads):
        super().__init__();self.attention=Attention(r,p+'.attn1',heads);self.ff=FeedForward(r,p+'.ff');r.strict(p+'.')
    def forward(self,x,rope,mask,chunk,check):
        x=x+self.attention(rms(x),rope=rope,mask=mask,chunk=chunk,check=check)
        return x+self.ff(rms(x))


class Connector(nn.Module):
    def __init__(self,r,p,heads,cfg):
        super().__init__();self.cfg=cfg
        self.blocks=nn.ModuleList(ConnectorBlock(r,p+f'transformer_1d_blocks.{i}',heads) for i in indices(r.keys,p+'transformer_1d_blocks.'))
        first=self.blocks[0].attention;self.heads=heads;self.head_dim=first.head_dim;self.width=first.q.in_features
        if self.width!=heads*self.head_dim:raise ValueError(f'{p}: connector width mismatch.')
        reg=r.get(p+'learnable_registers') if p+'learnable_registers' in r.keys else None
        if reg is not None and (reg.ndim!=2 or reg.shape[1]!=self.width or not reg.shape[0] or not reg.is_floating_point()):raise ValueError(f'{p}: invalid register matrix.')
        self.register_buffer('registers',reg);r.strict(p)

    def forward(self,x,*,chunk=128,check=lambda:None):
        if x.ndim!=3 or x.shape[0]!=1 or x.shape[-1]!=self.width or not x.shape[1]:raise ValueError('LTX connector input mismatch.')
        # ComfyUI trims left padding before projection and fills the tail of
        # the 1024-token context with repeated learned register positions.
        if self.registers is not None:
            n=x.shape[1];r=self.registers.shape[0];target=ceil(max(n,self.cfg.connector_min)/r)*r
            if target>n:x=torch.cat((x,self.registers.to(x).repeat(target//r,1)[None,n:target]),1)
        pos=torch.arange(x.shape[1],device=x.device,dtype=torch.float32).reshape(1,-1,1)
        rope=rope_frequencies(pos,self.heads,self.head_dim,self.cfg.connector_max,self.cfg.theta,x.dtype)
        for block in self.blocks:
            check();x=block(x,rope,None,chunk,check)
        return rms(x)


def load_connector(ck,p,kind,cfg=None,check=lambda:None):
    if kind not in ('video','audio'):raise ValueError('Invalid LTX connector kind.')
    cfg=cfg or AVConfig.from_checkpoint(ck);r=Reader(ck);r.check=check
    return Connector(r,p+kind+'_embeddings_connector.',cfg.connector_video_heads if kind=='video' else cfg.connector_audio_heads,cfg).eval().requires_grad_(False)


def time_embedding(t,width,dtype):
    if width%2 or width<2:raise ValueError('Invalid timestep frequency width.')
    phase=t.float()[...,None]*torch.exp(-log(10000.)*torch.arange(width//2,device=t.device,dtype=torch.float32)/(width//2))
    return torch.cat((phase.cos(),phase.sin()),-1).to(dtype)


class TimeProjection(nn.Module):
    def __init__(self,r,p,width,count):
        super().__init__();self.width=width;self.count=count
        self.first=r.linear(p+'.emb.timestep_embedder.linear_1');self.second=r.linear(p+'.emb.timestep_embedder.linear_2');self.out=r.linear(p+'.linear')
        if self.first.out_features!=width or (self.second.in_features,self.second.out_features)!=(width,width) or (self.out.in_features,self.out.out_features)!=(width,count*width):raise ValueError(f'{p}: timestep projection shape mismatch.')
        r.strict(p+'.')
    def forward(self,t,dtype):
        x=time_embedding(t,self.first.in_features,dtype)
        x=self.second(F.silu(self.first(x)))
        return self.out(F.silu(x)).unflatten(-1,(self.count,self.width)),x


class ModalityHead(nn.Module):
    def __init__(self,r,p,name,width,token_width,mods):
        super().__init__();self.width=width
        self.input=r.linear(p+name+'patchify_proj');self.output=r.linear(p+name+'proj_out')
        if (self.input.in_features,self.input.out_features)!=(token_width,width) or (self.output.in_features,self.output.out_features)!=(width,token_width):raise ValueError('LTX input/output width mismatch.')
        self.time=TimeProjection(r,p+name+'adaln_single',width,mods)
        self.prompt=TimeProjection(r,p+name+'prompt_adaln_single',width,2) if p+name+'prompt_adaln_single.linear.weight' in r.keys else None
        table=r.get(p+name+'scale_shift_table',(2,width));self.register_buffer('table',table)
    def finish(self,x,emb):
        shift,scale=(self.table.to(x)[None,None]+emb.unsqueeze(-2)).unbind(-2)
        return self.output(token_affine(F.layer_norm(x,(self.width,),eps=1e-6),scale,shift))


class AVTransformer(nn.Module):
    def __init__(self,r,p,cfg):
        super().__init__();self.cfg=cfg
        self.blocks=nn.ModuleList(AVBlock(r,p+f'transformer_blocks.{i}',cfg.video_heads,cfg.audio_heads) for i in indices(r.keys,p+'transformer_blocks.'))
        first=self.blocks[0];v,a=first.vdim,first.adim
        mods=first.vtable.shape[0]
        if any((b.vdim,b.adim,b.vtable.shape[0])!=(v,a,mods) for b in self.blocks):raise ValueError('LTX AV blocks have inconsistent widths.')
        self.video=ModalityHead(r,p,'',v,128,mods);self.audio=ModalityHead(r,p,'audio_',a,128,mods)
        self.v_cross=TimeProjection(r,p+'av_ca_video_scale_shift_adaln_single',v,4)
        self.a_cross=TimeProjection(r,p+'av_ca_audio_scale_shift_adaln_single',a,4)
        self.v_gate=TimeProjection(r,p+'av_ca_a2v_gate_adaln_single',v,1)
        self.a_gate=TimeProjection(r,p+'av_ca_v2a_gate_adaln_single',a,1)
        self.register_buffer('keyframe_embedding',r.get(p+'keyframes_abs_pos_embedding',(1,v)) if p+'keyframes_abs_pos_embedding' in r.keys else None)
        # Connector modules use their own residency phase. Their tensor lists
        # are validated separately. Everything else must be consumed here.
        unknown=[k for k in r.keys-r.used if k.startswith(p) and not any(k.startswith(p+x+'_embeddings_connector.') for x in ('video','audio'))]
        if unknown:raise ValueError(f'Unsupported/unconsumed DiT tensors: {sorted(unknown)[:12]} ({len(unknown)} total).')

    def forward(self,video,audio,geometry,context,sigma,*,audio_sigma=None,chunk=128,check=lambda:None,video_mask=None,guide_frames=(),guide_strengths=()):
        from .guides import guide_bounds,GuideBias
        base_shape=geometry.video_shape;expected=(*base_shape[:2],base_shape[2]+len(guide_frames),*base_shape[3:])
        if tuple(video.shape)!=expected or tuple(audio.shape)!=geometry.audio_shape:raise ValueError('LTX DiT latent shape mismatch.')
        if len(guide_frames)!=len(guide_strengths) or (guide_frames and (video_mask is None or tuple(guide_frames)!=(0,geometry.frames-1))):raise ValueError('Invalid LTX appended guides.')
        if video.dtype!=audio.dtype or video.device!=audio.device:raise ValueError('LTX stream dtype/device mismatch.')
        cfg=self.cfg;dt=video.dtype;dev=video.device;block=self.blocks[0]
        vc,ac=(c.to(video) for c in context)
        if vc.shape[-1]!=block.video_text.k.in_features or ac.shape[-1]!=block.audio_text.k.in_features:raise ValueError('LTX connector output does not match cross attention.')
        sv=torch.as_tensor(sigma,device=dev,dtype=torch.float32).reshape(1,1)
        sa=torch.as_tensor(sigma if audio_sigma is None else audio_sigma,device=dev,dtype=torch.float32).reshape(1,1)
        if not torch.isfinite(sv).all() or not torch.isfinite(sa).all() or not (0<=sv<=1).all() or not (0<=sa<=1).all():raise ValueError('LTX sigma outside [0,1].')
        vb,ab=position_bounds(geometry,dev);vb=guide_bounds(vb,geometry,guide_frames)
        def pos(bounds,middle):return (bounds[0]+bounds[1])*.5 if middle else bounds[0]
        patches=video.shape[3]*video.shape[4]
        vt=sv
        if video_mask is not None:
            if video_mask.shape!=(1,1,video.shape[2],1,1) or not torch.isfinite(video_mask).all() or (video_mask<0).any() or (video_mask>1).any():raise ValueError('Invalid LTX per-frame denoise mask.')
            vt=sv*video_mask.to(sv).reshape(1,-1)
        def make(head,ctx,x,t,global_t,other,cross,gate,bounds,maxpos,selfattn,crossattn):
            mods,emb=head.time(t*cfg.timestep_scale,dt)
            cm,_=cross(t*cfg.timestep_scale,dt);gm,_=gate(other*cfg.cross_scale,dt)
            prompt=head.prompt(global_t*cfg.timestep_scale,dt)[0] if head.prompt is not None else None
            # Frame-major coefficients broadcast over spatial tokens in AVBlock.
            # Never repeat full AdaLN tables over the latent grid.
            ro=rope_frequencies(pos(bounds,cfg.middle),selfattn.heads,selfattn.head_dim,maxpos,cfg.theta,dt)
            cr=rope_frequencies(pos(bounds,True)[...,:1],crossattn.heads,crossattn.head_dim,[max(cfg.video_max[0],cfg.audio_max[0])],cfg.theta,dt)
            return Stream(head.input(x),ctx,mods,cm,gm,rope=ro,cross_rope=cr,prompt_modulation=prompt),emb
        vglobal=vt.max(dim=1,keepdim=True).values
        v,ve=make(self.video,vc,patch_video(video),vt,vglobal,sa,self.v_cross,self.v_gate,vb,cfg.video_max,block.video_self,block.a2v)
        if self.keyframe_embedding is not None:
            # The first generated frame has the single-frame marker; appended reference planes do not.
            vx=v.x.clone();vx[:,:patches]+=self.keyframe_embedding.to(vx);v=replace(v,x=vx)
        if guide_frames and any(s!=1. for s in guide_strengths):v=replace(v,self_mask=GuideBias(geometry.video_tokens,patches,guide_strengths))
        a,ae=make(self.audio,ac,patch_audio(audio),sa,sa,vglobal,self.a_cross,self.a_gate,ab,cfg.audio_max,block.audio_self,block.v2a)
        for layer in self.blocks:
            check();vx,ax=layer(v,a,chunk=chunk,check=check);v=replace(v,x=vx);a=replace(a,x=ax)
        check();out=self.video.finish(v.x,ve).reshape(1,video.shape[2],video.shape[3],video.shape[4],128).permute(0,4,1,2,3).contiguous()
        return out,unpatch_audio(self.audio.finish(a.x,ae),geometry)


def load_transformer(ck,p,cfg=None,check=lambda:None):
    cfg=cfg or AVConfig.from_checkpoint(ck);r=Reader(ck);r.check=check
    return AVTransformer(r,p,cfg).eval().requires_grad_(False)
