"""Native stock H3 ViT3D decoder, using Comfy-format weights, no pipeline imports.

Architecture reference: MiniMax-AI/MiniMax-H3 Ref2VA/video_vae (Apache-2.0),
vae_vit.py, base_module.py, attention.py, func.py, klvae.py and source/config.json.
Checkpoint naming and packed QKV layout follow the public Comfy checkpoint format.
This module implements the stock video decoder; the CNN encoder is in video_encoder.py. Sol/image VAEs are not supported.
"""
from dataclasses import dataclass
from collections import OrderedDict
import math
import os
from threading import RLock
from time import perf_counter
from weakref import WeakKeyDictionary
import torch
from torch import nn
from torch.nn import functional as F
from .layers import load_projection, rotate_half, FeedForward


@dataclass(frozen=True)
class VideoDecoderSpec:
    channels: int = 24
    heads: int = 32
    head_dim: int = 64
    layers: int = 36
    registers: int = 4
    patch: int = 16
    rotary_dim: int = 48
    tile_latents: int = 16
    overlap_latents: int = 4

    @property
    def hidden(self): return self.heads * self.head_dim


H3_VIDEO = VideoDecoderSpec()


def frames_for_latents(t):
    if t == 1: return 1
    if t < 2 or (t-2)%5: raise ValueError('Expected H3 latent length 1 or 5k+2.')
    return 17*((t-2)//5)+5


def tile_starts(length, tile, overlap):
    if length <= 0 or not 0 <= overlap < tile: raise ValueError('Invalid tile geometry.')
    if length <= tile: return [0]
    count=1+math.ceil((length-tile)/(tile-overlap))
    return [i*(length-tile)//(count-1) for i in range(count)]


def blend_overlap(left,right,n,axis):
    if n == 0: return torch.cat((left,right),dim=axis)
    if n < 0 or n > min(left.shape[axis],right.shape[axis]): raise ValueError('Invalid overlap.')
    shape=[1]*left.ndim;shape[axis]=n
    w=(torch.arange(n,device=left.device,dtype=torch.float32)/n).reshape(shape)
    old=left.narrow(axis,left.shape[axis]-n,n)
    new=right.narrow(axis,0,n)
    mixed=old.lerp(new,w.to(old.dtype))
    return torch.cat((left.narrow(axis,0,left.shape[axis]-n),mixed,right.narrow(axis,n,right.shape[axis]-n)),dim=axis)


def tile_angles(t,h,w,spec,device):
    axes=[(torch.arange(n,device=device,dtype=torch.float32)+.5)*(2/n)-1 for n in (t,h,w)]
    xyz=torch.cartesian_prod(*axes).reshape(-1,3)
    xyz=F.pad(xyz,(0,0,0,spec.registers+1))
    n=spec.rotary_dim//6
    freq=100.**(-torch.arange(n,device=device,dtype=torch.float32)/n)
    return (xyz[:,:,None]*freq[None,None,:]*(2*math.pi)).flatten(1)


def _tile_limit(device):
    # A cap, never a request to exceed the current free memory. 1 selects
    # the original implementation, including its original CPU composites.
    if device.type != 'cuda':
        return 1
    try:
        cap = int(os.getenv('SPAGHUI_H3_VAE_BATCH', '6'))
    except ValueError:
        cap = 4
    return 6 if cap == 6 else min(4, max(1, cap))


def _budget(device):
    # Driver free memory plus unused blocks already held by this allocator.
    # Fragmentation and other processes can still change this estimate.
    free, _ = torch.cuda.mem_get_info(device)
    cached = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    return max(0, free + max(0, cached) - 512 * 2**20)


def _plan(z, spec, limit, available):
    # One spatial pass sees five latent frames for a still, seven for video.
    t = 5 if z.shape[2] == 1 else 7
    h, w = z.shape[-2:]
    tile, pad, p = spec.tile_latents, spec.overlap_latents, spec.patch
    count = len(tile_starts(h, tile, pad)) * len(tile_starts(w, tile, pad))
    row = 3 * 4 * t * p * p * min(h, tile) * w * 4
    canvas = 3 * 4 * t * p * p * h * w * 4
    # Allow for projections, SwiGLU, attention scratch and RGB unpacking.
    per_tile = 256 * 2**20
    # Use six only for complete video groups with room for the GPU canvas,
    # packed output and extra allocator headroom. Otherwise keep the old plan
    # (including its GPU canvas when it fits) rather than spilling a row to CPU.
    if limit == 6 and z.shape[2] >= 7 and count % 6 == 0:
        packed = 3 * 22 * p * p * h * w * 4
        if row + canvas + packed + 6 * per_tile + 512 * 2**20 <= available:
            return 6, True
    batch = min(limit, 4, count, max(1, (available - row) // per_tile))
    return batch, canvas + row + batch * per_tile <= available


def _rotate_tiles(x, cos, sin):
    # Same split-half rotation as rotate_half. Share coefficients across
    # heads, tiles, Q/K and all blocks, never across different geometries.
    d = cos.shape[-1]
    a, b = x[..., :d], x[..., d:2*d]
    return torch.cat((a*cos - b*sin, b*cos + a*sin, x[..., 2*d:]), dim=-1)


def _place(target, part, start, overlap, axis, ramps):
    """Append to a preallocated row/canvas, preserving left-then-top blending."""
    size = part.shape[axis]
    if overlap:
        key = (overlap, axis, target.device)
        if key not in ramps:
            shape = [1] * target.ndim
            shape[axis] = overlap
            ramps[key] = (torch.arange(overlap, device=target.device,
                                       dtype=torch.float32) / overlap).reshape(shape)
        target.narrow(axis, start, overlap).lerp_(part.narrow(axis, 0, overlap), ramps[key])
    target.narrow(axis, start + overlap, size - overlap).copy_(
        part.narrow(axis, overlap, size - overlap))


class _KernelUnavailable(Exception):
    """Retry a window before any part of it is published."""


class _KitchenTiles:
    """Per-decode scratch. No weights, CUDA buffers or callables in the CPU cache."""

    def __init__(self, linear, rope, attention):
        self.linear = linear
        self.rope = rope
        self.attention = attention
        self.label = 'Kitchen-INT8' if attention is not None else 'Kitchen-SDPA'
        self.table = None

    def prepare(self, t, h, w, spec, device, dtype):
        # The tile grid and token count stay constant across all temporal windows.
        if self.table is None:
            theta = tile_angles(t, h, w, spec, device)
            c, s = theta.cos(), theta.sin()
            self.table = torch.stack((c, -s, s, c), -1).reshape(
                1, len(theta), 1, theta.shape[-1], 2, 2).to(dtype)
            self.scale = torch.ones(spec.head_dim, dtype=dtype, device=device)

    def project(self, layer, x, *, norm=None, skip=None, scale=None, swiglu=False):
        bias = layer.bias
        if bias is not None and bias.dtype != x.dtype:
            bias = bias.to(x.dtype)
        return self.linear(
            x, layer.weight, layer.scale, bias=bias, out_dtype=x.dtype,
            convrot=True, convrot_groupsize=layer.group_size,
            input_act='rms_norm' if norm is not None else ('swiglu' if swiglu else None),
            input_act_weight=norm.weight if norm is not None else None,
            input_act_eps=norm.eps if norm is not None else 0.,
            residual=skip, residual_scale=scale)

    def block(self, block, x):
        s = block.spec
        # The linear kernels consume flat rows. Attention sees independent tiles.
        q, k, v = self.project(block.qkv, x, norm=block.norm1).view(
            -1, self.table.shape[1], s.heads, 3 * s.head_dim).chunk(3, -1)
        self.rope(q, k, self.table, self.scale, epsilon=1e-5, rot_dim=s.rotary_dim)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if self.attention is None:
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.)
        else:
            y = self.attention(q, k, v)
        del q, k, v
        rows = y.transpose(1, 2).reshape(-1, s.hidden)
        x = self.project(block.out, rows, skip=x, scale=block.scale1)
        del rows, y
        pair = self.project(block.ff.first, x, norm=block.norm2)
        return self.project(block.ff.second, pair, swiglu=True, skip=x, scale=block.scale2)


def _select_kernels(decoder):
    mode = os.getenv('SPAGHUI_H3_VAE_KERNELS', 'auto').strip().lower()
    if (mode not in ('auto', 'sdpa') or not decoder.mean.is_cuda
            or decoder.training or torch.is_grad_enabled()
            or decoder.embed.weight.dtype not in (torch.float16, torch.bfloat16)
            or not decoder.blocks or decoder.spec.rotary_dim % 6):
        return None
    from ..convrot import ConvRotLinear
    if not all(type(layer) is ConvRotLinear for block in decoder.blocks
               for layer in (block.qkv, block.out, block.ff.first, block.ff.second)):
        return None
    try:
        import comfy_kitchen as ck
        from .layers import kitchen_attention
        rope = getattr(ck, 'rms_rope_split_half_', None)
        if callable(rope) and callable(getattr(ck, 'int8_linear', None)):
            attn = kitchen_attention(decoder.mean.device) if mode == 'auto' else None
            return _KitchenTiles(ck.int8_linear, rope, attn)
    except (ImportError, OSError, AttributeError, TypeError):
        pass
    return None


def _plan_key(plan):
    return (*plan[:2], plan[2].label if len(plan) > 2 and plan[0] > 1 else 'native')


class VideoBlock(nn.Module):
    def __init__(self,norm1,norm2,scale1,scale2,qkv,out,ff,spec):
        super().__init__();self.norm1=norm1;self.norm2=norm2;self.qkv=qkv;self.out=out;self.ff=ff;self.spec=spec
        self.register_buffer('scale1',scale1);self.register_buffer('scale2',scale2)

    def forward(self,x,angles):
        s=self.spec
        if isinstance(angles, _KitchenTiles):
            try:
                return angles.block(self, x)
            except torch.cuda.OutOfMemoryError:
                raise
            except (TypeError, ValueError, AssertionError, RuntimeError) as error:
                # A failed in-place rotation may have modified Q/K. Rebuild
                # from the latent window, never rerun on partially rotated data.
                if type(error) not in (TypeError, ValueError, AssertionError, RuntimeError, NotImplementedError):
                    raise
                if 'cuda error' in str(error).lower():
                    raise
                raise _KernelUnavailable(str(error)) from error
        if isinstance(angles, tuple):
            # Keep projections 2-D for packed INT8 kernels, but use an independent
            # attention batch axis so one tile can never attend to another.
            cos, sin = angles
            length = cos.shape[1]
            q, k, v = self.qkv(self.norm1(x)).reshape(
                -1, length, s.heads, 3*s.head_dim).chunk(3, -1)
            q = _rotate_tiles(F.rms_norm(q, (s.head_dim,), eps=1e-5), cos, sin)
            k = _rotate_tiles(F.rms_norm(k, (s.head_dim,), eps=1e-5), cos, sin)
            y = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), dropout_p=0.)
            del q, k, v
            x = x + self.out(y.transpose(1, 2).reshape(-1, s.hidden)) * self.scale1
            del y
            return x + self.ff(self.norm2(x)) * self.scale2
        # Decoder checkpoint fuses Q/K/V *within each head*, unlike the DiT.
        q,k,v=self.qkv(self.norm1(x)).reshape(-1,s.heads,3*s.head_dim).chunk(3,-1)
        q=rotate_half(F.rms_norm(q,(s.head_dim,),eps=1e-5),angles)
        k=rotate_half(F.rms_norm(k,(s.head_dim,),eps=1e-5),angles)
        y=F.scaled_dot_product_attention(*(a.transpose(0,1).unsqueeze(0).contiguous() for a in (q,k,v)),dropout_p=0.)
        x=x+self.out(y[0].transpose(0,1).reshape(-1,s.hidden))*self.scale1
        return x+self.ff(self.norm2(x))*self.scale2


# A checkpoint can be reopened for every segment. Keep at most one recent
# sequence of raw CPU windows, without retaining its owner, decoder or CUDA data.
_windows = WeakKeyDictionary()
_window_lock = RLock()


class _WindowReuse:
    def __init__(self, decoder, z, plan):
        self.owner = getattr(decoder, '_h3_window_owner', None)
        self.data = OrderedDict()
        self.hits = self.capacity = self.cost = 0
        self.plan = _plan_key(plan)
        if self.owner is None or torch.is_grad_enabled() or decoder.training:
            return
        try:
            with _window_lock:
                previous = _windows.pop(self.owner, None)
                _windows.clear()
        except TypeError:
            return  # No stable weak key for a custom component.
        if z.shape[2] < 7 or os.getenv('SPAGHUI_H3_VAE_REUSE', '1') == '0':
            return
        identity = getattr(self.owner, 'identity', None)
        if not isinstance(identity, tuple) or len(identity) != 2:
            return
        path, stamp = identity
        try:
            info = os.stat(path)
        except (OSError, TypeError):
            return
        if (info.st_mtime_ns, info.st_size) != stamp:
            return
        import psutil
        mib = 2 ** 20
        try:
            cap = int(os.getenv('SPAGHUI_H3_VAE_CACHE_MIB', '768'))
        except ValueError:
            cap = 768
        free = psutil.virtual_memory().available
        limit = getattr(self.owner, 'ram_gib', 0)
        if limit:
            free = min(free, limit * 2**30 - psutil.Process().memory_info().rss)
        # Leave room for the caller's full float32 video and its concatenation.
        h, w = z.shape[-2:]
        frame = h * w * decoder.spec.patch**2 * 3 * 4
        budget = min(cap * mib, (free - 2*frame*frames_for_latents(z.shape[2])) // 4)
        self.cost = frame * 22 + 7 * h * w * decoder.spec.channels * 4
        self.capacity = max(0, min(256, int(budget // self.cost)))
        self.profile = (identity, decoder.spec, decoder.mean.device,
                        decoder.embed.weight.dtype, h, w, self.plan)
        if previous is not None and previous[0] == self.profile:
            self.data = previous[1]
            while len(self.data) > self.capacity:
                self.data.popitem(last=False)

    def window(self, decoder, z, check, plan, windows_left):
        if self.capacity:
            # Compare every byte, including both context latents. The window
            # position is irrelevant: all decoder coordinates are tile-local.
            key = z.contiguous().numpy().tobytes()
            cached = self.data.get(key)
            if cached is not None:
                self.hits += 1
                self.data.move_to_end(key)
                return cached[:, :, :17], cached[:, :, 17:].contiguous()
        chunk = decoder._decode_window(z, check, plan)
        packed = chunk.shape[2] == 22
        if packed:
            main, tail = chunk[:, :, :17], chunk[:, :, 17:].contiguous()
        else:
            main, tail = chunk[:, :, 3:20], chunk[:, :, 23:28].contiguous()
        if self.capacity and _plan_key(plan) != self.plan:
            self.capacity = 0
            self.data.clear()
        # With a small cache, preserve the previous suffix until we reach it.
        # Caching early misses would evict those hits before the next seam.
        if self.capacity and windows_left <= self.capacity:
            while len(self.data) >= self.capacity:
                self.data.popitem(last=False)
            # The compact CPU slab is already independent of the canvas.
            # Blending and normalization return fresh tensors.
            try:
                self.data[key] = chunk if packed else torch.cat((main, tail), dim=2)
            except (MemoryError, torch.OutOfMemoryError):
                self.capacity = 0
                self.data.clear()
        return main, tail

    def commit(self):
        if self.data:
            with _window_lock:
                _windows.clear()
                _windows[self.owner] = (self.profile, self.data)


class H3VideoDecoder(nn.Module):
    def __init__(self,spec,mean,std,post,embed,registers,blocks,norm,head):
        super().__init__();self.spec=spec;self.post=post;self.embed=embed;self.blocks=nn.ModuleList(blocks);self.norm=norm;self.head=head
        self.register_buffer('mean',mean.reshape(1,-1,1,1,1));self.register_buffer('std',std.reshape(1,-1,1,1,1))
        self.register_buffer('registers',registers)
        self.register_buffer('pixel_mean',torch.tensor([.485,.456,.406]).reshape(1,3,1,1,1),persistent=False)
        self.register_buffer('pixel_std',torch.tensor([.229,.224,.225]).reshape(1,3,1,1,1),persistent=False)

    def _tile(self,z,check):
        s=self.spec;t,h,w=z.shape[-3:];n=t*h*w
        x=self.embed(self.post(z).flatten(2).transpose(1,2)[0])
        x=torch.cat((x,self.registers[0],x.new_zeros(1,s.hidden)),dim=0)
        angles=tile_angles(t,h,w,s,x.device)
        for block in self.blocks:
            check();x=block(x,angles)
        p=s.patch
        # Projection rows are [RGB, temporal subpixel, y, x].
        x=self.head(self.norm(x[:n])).reshape(t,h,w,3,4,p,p)
        return x.permute(3,0,4,1,5,2,6).reshape(1,3,4*t,p*h,p*w).float().cpu()

    def _spatial(self,z,check):
        s=self.spec;t,h,w=z.shape[-3:];p=s.patch
        ys=tile_starts(h,s.tile_latents,s.overlap_latents);xs=tile_starts(w,s.tile_latents,s.overlap_latents)
        canvas=None
        for y in ys:
            row=None
            for x in xs:
                check()
                tile=z[...,y:y+s.tile_latents,x:x+s.tile_latents].to(self.mean.device,dtype=self.embed.weight.dtype)
                part=self._tile(tile,check)
                row=part if row is None else blend_overlap(row,part,row.shape[-1]-x*p,-1)
            canvas=row if canvas is None else blend_overlap(canvas,row,canvas.shape[-2]-y*p,-2)
        return canvas

    def _tile_group(self, tiles, rotation, check):
        s = self.spec
        batch, _, t, h, w = tiles.shape
        n, p = t*h*w, s.patch
        x = self.post(tiles).flatten(2).transpose(1, 2)
        x = self.embed(x.reshape(batch*n, s.channels)).reshape(batch, n, s.hidden)
        x = torch.cat((x, self.registers.expand(batch, -1, -1),
                       x.new_zeros(batch, 1, s.hidden)), dim=1).reshape(-1, s.hidden)
        for block in self.blocks:
            check()
            x = block(x, rotation)
        x = x.reshape(batch, -1, s.hidden)[:, :n].reshape(-1, s.hidden)
        x = self.head(self.norm(x)).reshape(batch, t, h, w, 3, 4, p, p)
        return x.permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(batch, 3, 4*t, h*p, w*p).float()

    def _spatial_grouped(self, z, check, batch, gpu_canvas, kernels=None):
        s = self.spec
        t, h, w = z.shape[-3:]
        p, tile = s.patch, s.tile_latents
        th, tw = min(h, tile), min(w, tile)
        ys = tile_starts(h, tile, s.overlap_latents)
        xs = tile_starts(w, tile, s.overlap_latents)
        coords = [(y, x) for y in ys for x in xs]
        device, dtype = self.mean.device, self.embed.weight.dtype
        z = z.to(device=device, dtype=dtype)
        if kernels is None:
            angles = tile_angles(t, th, tw, s, device)
            rotation = (angles.cos().to(dtype)[None, :, None, :],
                        angles.sin().to(dtype)[None, :, None, :])
        else:
            kernels.prepare(t, th, tw, s, device, dtype)
            rotation = kernels
        row = torch.empty((1, 3, 4*t, th*p, w*p), dtype=torch.float32, device=device)
        canvas = torch.empty((1, 3, 4*t, h*p, w*p), dtype=torch.float32,
                             device=device if gpu_canvas else 'cpu')
        ramps = {}
        bottom = right = 0
        for start in range(0, len(coords), batch):
            check()
            group = coords[start:start+batch]
            tiles = torch.cat([z[..., y:y+th, x:x+tw] for y, x in group], dim=0)
            parts = self._tile_group(tiles, rotation, check)
            for i, (y, x) in enumerate(group):
                _place(row, parts[i:i+1], x*p, right - x*p, -1, ramps)
                right = (x + tw)*p
                if x == xs[-1]:
                    # Very large canvases remain on CPU. Only the completed
                    # strip crosses the bus in that case, never individual tiles.
                    _place(canvas, row if gpu_canvas else row.cpu(), y*p, bottom - y*p, -2, ramps)
                    bottom = (y + th)*p
                    right = 0
            del parts, tiles
        if kernels is not None and gpu_canvas and t == 7:
            # Drop six temporal padding frames before transfer. Keep the 5
            # overlap frames untouched, even when a window will be cached.
            return torch.cat((canvas[:, :, 3:20], canvas[:, :, 23:28]), dim=2).cpu()
        return canvas.cpu()

    def _decode_window(self, z, check, plan):
        while plan[0] > 1:
            check()
            try:
                return self._spatial_grouped(z, check, *plan)
            except _KernelUnavailable as exc:
                from studio_log import log
                if plan[0] == 6:
                    # Some kernels only support smaller batches. Keep Kitchen
                    # and retry this window from its original latents first.
                    plan[0] = 4
                    log.warning('H3 Video VAE: retrying Kitchen at batch=4 (%s)', str(exc)[:180])
                    continue
                log.warning('H3 Video VAE: Kitchen unavailable, retrying with native kernels (%s)',
                            str(exc)[:180])
                del plan[2:]
                continue
            except torch.cuda.OutOfMemoryError:
                pass
            except ValueError as exc:
                if not str(exc).startswith('Dynamic VRAM needs about '):
                    raise
            # Retry only this uncommitted window after unwinding the failed
            # call, before yielding pixels. Keep the smaller plan for this run.
            if plan[0] == 6:
                plan[0] = 4
            elif plan[1]:
                plan[1] = False
            else:
                plan[0] = max(1, plan[0] // 2)
            if self.mean.is_cuda:
                torch.cuda.empty_cache()
            from studio_log import log
            log.warning('H3 Video VAE: memory pressure, retrying window with batch=%d, %s canvas',
                        plan[0], 'GPU' if plan[1] else 'CPU')
        return self._spatial(z, check)

    def iter_decode(self,z,*,check=lambda:None):
        """Yield contiguous float32 RGB chunks on CPU. One batch at a time."""
        if z.ndim!=5 or z.shape[0]!=1 or z.shape[1]!=self.spec.channels or min(z.shape)<=0:
            raise ValueError('Expected single H3 video latent [1,C,T,H,W].')
        t=z.shape[2];expected=frames_for_latents(t)
        limit = _tile_limit(self.mean.device)
        plan = [1, False]
        if limit > 1:
            plan[:] = _plan(z, self.spec, limit, _budget(self.mean.device))
        started = perf_counter()
        if plan[0] > 1:
            kernels = _select_kernels(self)
            # The six-tile memory estimate targets fused INT8 attention.
            # SDPA can require much larger temporary score matrices.
            if plan[0] == 6 and (kernels is None or kernels.attention is None):
                plan[0] = 4
            if kernels is not None:
                plan.append(kernels)
            del kernels
        reuse = _WindowReuse(self, z, plan)
        windows = 0
        def report():
            if self.mean.is_cuda:
                from studio_log import log
                hits = f' · reuse={reuse.hits}/{windows}' if reuse.capacity else ' · reuse=off'
                log.info('H3 Video VAE · %d frames · mode=%s · batch=%d%s · %.2f s',
                         expected, _plan_key(plan)[2], plan[0], hits, perf_counter()-started)
        if not torch.isfinite(z).all():raise ValueError('Nonfinite video latent.')
        # Do normalization before moving each bounded tile to the device.
        z=z.detach().float().cpu()*self.std.float().cpu()+self.mean.float().cpu()
        pixel_std, pixel_mean = self.pixel_std.cpu(), self.pixel_mean.cpu()
        def finish(x):return (x*pixel_std+pixel_mean).clamp_(0,1)
        if t==1:
            yield finish(self._decode_window(z.expand(-1,-1,5,-1,-1),check,plan)[:,:,3:4])
            report()
            return
        if t==2:
            z=torch.cat((z,z[:,:,-1:].expand(-1,-1,5,-1,-1)),dim=2)
        remaining=expected;prev=None
        for start in range(0,z.shape[2]-2,5):
            check()
            main, tail = reuse.window(self, z[:,:,start:start+7], check, plan, (z.shape[2]-start-2)//5)
            windows += 1
            if prev is not None:main=blend_overlap(prev,main,5,2)
            count=min(remaining,main.shape[2]);remaining-=count
            if count:yield finish(main[:,:,:count])
            prev=tail
            del main, tail
            if not remaining:break
        if remaining and prev is not None:
            count=min(remaining,prev.shape[2]);remaining-=count;yield finish(prev[:,:,:count])
        if remaining:raise RuntimeError('H3 video frame plan did not complete.')
        reuse.commit()
        report()

    def decode(self,z,*,check=lambda:None):
        return torch.cat(list(self.iter_decode(z,check=check)),dim=2)

    forward=decode


def load_video_decoder(checkpoint,*,spec=H3_VIDEO,device='cpu',dtype=torch.bfloat16,check=lambda:None,progress=lambda i,n:None):
    """Load only decode-side weights; preserve packed INT8 projections."""
    s=spec;d=s.hidden;keys=set(checkpoint.keys());used=set()
    if s.rotary_dim%6 or not 0<s.rotary_dim<=s.head_dim or s.layers<1:raise ValueError('Invalid decoder geometry.')
    def tensor(key,shape,dt=dtype):
        check()
        if key not in keys:raise ValueError('Missing video VAE tensor '+key)
        v=checkpoint.get_tensor(key)
        if tuple(v.shape)!=tuple(shape) or not v.is_floating_point():raise ValueError('Invalid video VAE tensor '+key)
        used.add(key);return v.to(device=device,dtype=dt)
    def linear(key,ci,co):
        check()
        if not {key+'.weight',key+'.bias'}<=keys:raise ValueError('Missing video VAE linear '+key)
        m=load_projection(checkpoint,key,device,dtype)
        if (m.in_features,m.out_features)!=(ci,co) or getattr(m,'bias',None) is None:raise ValueError('Invalid video VAE linear '+key)
        used.update(k for k in keys if k in {key+'.weight',key+'.bias',key+'.comfy_quant',key+'.weight_scale'})
        return m
    def norm(key,kind):
        m=kind(d,eps=1e-5,device='meta');m.weight=nn.Parameter(tensor(key+'.weight',(d,)),requires_grad=False)
        if kind is nn.LayerNorm:m.bias=nn.Parameter(tensor(key+'.bias',(d,)),requires_grad=False)
        return m
    if 'latents_mean' not in keys and 'latents_std' not in keys and s == H3_VIDEO:
        # Default normalization constants of the stock 24-channel H3 format.
        mean=torch.tensor([.8580903411,-.9606591463,1.0661640167,-.5090325475,-.2727581859,-1.3675414324,-.2553254962,-.2690755427,-.5376840830,-.0464097299,.6657370329,.1969012767,-.5460608006,-.4035342038,-.2368302494,.2592845261,-.3013394475,.2113419920,-1.1206848621,.3581933379,-.0422514379,.2604829967,.2286409289,.7056031823],device=device)
        std=torch.tensor([1.2223774195,1.2767263651,1.6831774712,1.7549455166,1.5636216402,2.1941435337,.9653137922,1.0569885969,.8419489264,.7729952931,1.8955937624,.9468418360,.7996809483,.4498890042,.7197399735,.6936293244,2.9610950947,2.7694199085,3.0496184826,2.1088054180,3.2762262821,3.1627357006,2.2816812992,2.6127843857],device=device)
    else:
        mean=tensor('latents_mean',(s.channels,),torch.float32);std=tensor('latents_std',(s.channels,),torch.float32)
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std<=0).any():raise ValueError('Invalid video latent statistics.')
    post=nn.Conv3d(s.channels,s.channels,1,device='meta');post.weight=nn.Parameter(tensor('post_quant_conv.weight',(s.channels,s.channels,1,1,1)),requires_grad=False);post.bias=nn.Parameter(tensor('post_quant_conv.bias',(s.channels,)),requires_grad=False)
    embed=linear('decoder.x_embedder',s.channels,d)
    if not isinstance(embed,nn.Linear):raise ValueError('Expected dense video embedding.')
    registers=tensor('decoder.register_tokens',(1,s.registers,d))
    if 'decoder.mask_token' in keys: tensor('decoder.mask_token',(1,1,d))
    blocks=[]
    for i in range(s.layers):
        p=f'decoder.transformer_blocks.{i}.'
        blocks.append(VideoBlock(norm(p+'norm1',nn.RMSNorm),norm(p+'norm2',nn.RMSNorm),tensor(p+'scale1',(d,)),tensor(p+'scale2',(d,)),linear(p+'attn.to_qkv',d,3*d),linear(p+'attn.to_out',d,d),FeedForward(linear(p+'ff.w1',d,8*d),linear(p+'ff.w2',4*d,d)),s))
        progress(i+1,s.layers)
    m=H3VideoDecoder(s,mean,std,post,embed,registers,blocks,norm('decoder.norm_out',nn.LayerNorm),linear('decoder.proj_out',d,3*4*s.patch*s.patch))
    unused={k for k in keys if k.startswith(('decoder.','post_quant_conv.'))}-used
    if unused:raise ValueError('Unrecognized video VAE tensors: '+', '.join(sorted(unused)[:8]))
    return m.to(device).eval().requires_grad_(False)
