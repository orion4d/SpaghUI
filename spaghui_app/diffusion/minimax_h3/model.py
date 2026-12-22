"""Native H3 video DiT, pruned single-head checkpoints, with optional FL2VA endpoint references.

Consumes Qwen hidden states and *physical*, normalized audio/video latents.
No external inference framework. The raw heads point towards clean data; the
predictor returns noise-directed derivatives for the native AV Euler sampler.
Supports image, video and audio Ref2VA references, timeline guides (keyframes, guide audio)
and a held target audio for masked sampling. Multi-head PDD is not supported.
"""
import math
import torch
from torch import nn

from .layers import PackedAttention, FeedForward, load_projection, interpolate_curve, token_spans
from .packing import video_to_rows, audio_to_rows, rows_to_video, rows_to_audio
from .stack import StackInput, load_stack
from .guides import VISUAL_GUIDE_TIME, Keyframe, keyframe_positions
from .references import image_reference_positions


def _spatial_axis(size, area, device):
    # Center an area-normalized, half-open spatial grid in a 32-unit square.
    count = size // 2
    ratio = size / area
    return (16 * (1-ratio) + torch.arange(count, device=device, dtype=torch.float64) * (32*ratio/count))


def target_positions(text_count, video_shape, audio_count, *, device='cpu'):
    """Position triples for text, stereo audio, then video, batch size one."""
    _, _, frames, h, w = video_shape
    if min(text_count, frames, h, w, audio_count) < 1 or h % 2 or w % 2:
        raise ValueError('Invalid H3 target geometry.')
    area = math.sqrt(h*w)
    ys, xs = (_spatial_axis(n, area, device) for n in (h,w))
    # Each cycle of five latent frames spans 17 pixel frames / 24 fps.
    # Time units are audio-latent frames (40 Hz).
    f = torch.arange(frames, device=device, dtype=torch.int64)
    phase = f % 5
    pixel_starts = (f//5)*17 + torch.where(phase==0, 0, 1+4*(phase-1))
    ts = text_count + pixel_starts.to(torch.float64)*(40/24)
    v = torch.stack(torch.meshgrid(ts, ys, xs, indexing='ij'), dim=-1).reshape(-1,3)
    audio_t = torch.arange(audio_count, device=device, dtype=torch.float64) + text_count
    a = torch.zeros(2,audio_count,3,device=device,dtype=torch.float64)
    a[:,:,0] = audio_t
    a[0,:,2], a[1,:,2] = xs[0], xs[-1]
    text = torch.zeros(text_count,3,device=device,dtype=torch.float64)
    text[:,0] = torch.arange(text_count,device=device,dtype=torch.float64)
    return torch.cat((text,a.reshape(-1,3),v)).float()


class TextResidual(nn.Module):
    def __init__(self, norm_attn, norm_ffn, attention, ffn):
        super().__init__()
        self.norm_attn, self.norm_ffn = norm_attn, norm_ffn
        self.attention, self.ffn = attention, ffn

    def forward(self, states):
        states = states + self.attention(self.norm_attn(states))
        return states + self.ffn(self.norm_ffn(states))


class H3TargetDiT(nn.Module):
    def __init__(self, stack, text_in, refiner, text_norm, video_in, audio_in,
                 final_norm, final_mod, video_out, audio_out, inv_freq, dtype):
        super().__init__()
        self.stack = stack
        self.config = stack.config
        self.text_in, self.refiner, self.text_norm = text_in, nn.ModuleList(refiner), text_norm
        self.video_in, self.audio_in = video_in, audio_in
        self.final_norm, self.final_mod = final_norm, final_mod
        self.video_out, self.audio_out = video_out, audio_out
        self.register_buffer('inv_freq', inv_freq)
        self.compute_dtype = dtype
        if 6*inv_freq.numel() > self.config.head_dim:
            raise ValueError('Invalid H3 rotary width.')

    def refine_text(self, text):
        if text.ndim != 2 or text.shape[1] != self.config.text_width or not text.shape[0]:
            raise ValueError('Expected unrefined Qwen hidden states [tokens,text_width].')
        x = self.text_in(text.to(self.compute_dtype))
        for block in self.refiner:
            x = block(x)
        return self.text_norm(x)

    def forward(self, video, audio, text, sigma_v, sigma_a, *, refined=False, endpoints=(), text_tags=None, image_references=(), media_references=(),
                keyframes=(), audio_held=False, check=lambda: None, progress=lambda i,n: None):
        """``keyframes``: clean video/audio guides anywhere on the target timeline
        (guides.prepare_keyframes); they combine with FL2VA endpoints and with
        image or media references. ``audio_held``: the target audio is fixed
        (masked sampling) and carries the clean timestep."""
        if not (math.isfinite(sigma_v) and math.isfinite(sigma_a) and 0 <= sigma_v <= 1 and 0 <= sigma_a <= 1):
            raise ValueError('Invalid AV sigmas.')
        if video.device != audio.device or text.device != video.device:
            raise ValueError('All H3 inputs must be on the same device.')
        check()
        vr, ar = video_to_rows(video.float()), audio_to_rows(audio.float())
        if refined:
            if text.ndim != 2 or text.shape[1] != self.config.hidden or text.shape[0] == 0:
                raise ValueError('Invalid refined H3 text states.')
            text = text.to(self.compute_dtype)
        else:
            text = self.refine_text(text)
        nt, na, nv = len(text), len(ar), len(vr)
        # Projection islands stay FP32, while the attention stream uses compute dtype.
        # The target layout is unchanged in the absence of endpoint guides.
        positions = target_positions(nt, video.shape, audio.shape[-1], device=video.device)
        if image_references and media_references:
            raise ValueError('Image and media references are separate modes.')
        # FL2VA endpoints are video keyframes at the first and last frame.
        keyframes = (*(Keyframe('video', e.frame, e.rows, (1, 24, 1, *video.shape[-2:])) for e in endpoints), *keyframes)
        reference_segments=[]
        if image_references:
            positions = image_reference_positions(positions, nt, image_references)
            reference_segments=[('video',r.rows) for r in image_references]
        elif media_references:
            from .media_references import reference_layout
            positions,reference_segments=reference_layout(positions,nt,media_references)
        # Packed order: text | keyframes | references | target audio | target video.
        if keyframes:
            placed = keyframe_positions(positions, nt, video.shape, audio.shape[-1], keyframes)
            positions = torch.cat((positions[:nt], *placed, positions[nt:]))
        guide_segments=[*((k.kind,k.rows) for k in keyframes), *reference_segments]
        clean_audio = audio_held or bool(media_references) or any(kind=='audio' for kind,_ in guide_segments)
        ng=sum(len(r) for _,r in guide_segments)
        guide_layout=[(kind,len(r)) for kind,r in guide_segments]
        # Write FP32 projection islands in tiles straight into the BF16 stream.
        # Avoid full-resolution FP32 outputs, full BF16 copies, and cat's copy.
        rows = text.new_empty((nt+ng+na+nv,self.config.hidden))
        rows[:nt].copy_(text)
        offset=nt
        for kind,segment in [*guide_segments,('audio',ar),('video',vr)]:
            head = self.audio_in if kind=='audio' else self.video_in
            for a,b in token_spans(len(segment)):
                projected = head(segment[a:b].to(device=video.device,dtype=torch.float32))
                rows[offset+a:offset+b].copy_(projected)
                del projected
            offset+=len(segment)
        del vr,ar,guide_segments,segment,head
        angles = (positions.unsqueeze(-1) * self.inv_freq.float()).flatten(1)
        del positions
        times = torch.tensor([1-sigma_v, 1-sigma_a], device=video.device, dtype=torch.float32)
        # Separate timestep bank for the almost-clean image anchors.
        if ng or clean_audio:
            times = torch.cat((times, times.new_tensor([max(1-sigma_v, VISUAL_GUIDE_TIME)])))
        if clean_audio:
            # Keep visual guide bank at index 2, clean audio at index 3.
            times=torch.cat((times,times.new_tensor([1.])))
        ids = torch.empty(nt+ng+na+nv, device=video.device, dtype=torch.long)
        if text_tags is None:
            ids[:nt] = 1
        else:
            if text_tags.shape != (nt,) or text_tags.dtype != torch.long or not bool(((text_tags==0)|(text_tags==1)).all()):
                raise ValueError('Invalid Qwen visual/text modality tags.')
            ids[:nt] = text_tags.to(video.device)
        offset=nt
        for kind,count in guide_layout:
            ids[offset:offset+count] = 11 if kind=='audio' else 6
            offset+=count
        ids[nt+ng:nt+ng+na] = 11 if audio_held else 5
        ids[nt+ng+na:] = 0
        # Block 0 produces a new stream. Let the stack release the original
        # as soon as it replaces it, before the next block enters DynamicVRAM.
        stack_input = StackInput(rows)
        del rows
        hidden = self.stack(stack_input,times,ids,angles,check=check,progress=progress)
        del ids,angles
        check()
        mod = self.final_mod(interpolate_curve(self.stack.time_table,times[:2])).reshape(2,2,self.config.hidden)
        def output(segment, index, head):
            shift, scale = mod[index].unbind(0)
            result = segment.new_empty((len(segment),head.out_features),dtype=torch.float32)
            for a,b in token_spans(len(segment)):
                x = self.final_norm(segment[a:b]).float()
                x.mul_(1+scale.float()).add_(shift.float())
                result[a:b].copy_(head(x))
            return result
        dv = output(hidden[-nv:], 0, self.video_out)
        da = output(hidden[nt+ng:nt+ng+na], 1, self.audio_out)
        return -rows_to_video(dv,video.shape), -rows_to_audio(da)


def load_target_dit(checkpoint, *, dtype=torch.bfloat16, check=lambda: None, progress=lambda i,n: None):
    stack = load_stack(checkpoint,dtype=dtype,check=check,progress=progress)
    c = stack.config
    if c.refiner_layers < 1:
        raise ValueError('Missing H3 token refiner.')
    def linear(name, ins, outs, precision=dtype):
        module = load_projection(checkpoint,c.prefix+name,'cpu',precision)
        if (module.in_features,module.out_features) != (ins,outs):
            raise ValueError('Unexpected H3 projection dimensions: '+name)
        return module
    def norm(name, dim):
        w = checkpoint.get_tensor(c.prefix+name+'.weight')
        if w.shape != (dim,) or not w.is_floating_point():
            raise ValueError('Unexpected H3 norm: '+name)
        layer = nn.RMSNorm(dim,eps=1e-5,device='meta')
        layer.weight = nn.Parameter(w.to(dtype=dtype),requires_grad=False)
        return layer
    refiner=[]
    for i in range(c.refiner_layers):
        check()
        p=f'token_refiner.blocks.{i}.'
        inner=c.heads*c.head_dim
        attn=PackedAttention(linear(p+'attn.qkv_proj',c.hidden,3*inner),
                             linear(p+'attn.out_proj',inner,c.hidden),
                             norm(p+'attn.q_norm',c.head_dim),norm(p+'attn.k_norm',c.head_dim),c.heads)
        ff=FeedForward(linear(p+'mlp.fc1',c.hidden,2*c.ffn),linear(p+'mlp.fc2',c.ffn,c.hidden),chunked=True)
        refiner.append(TextResidual(norm(p+'norm1',c.hidden),norm(p+'norm2',c.hidden),attn,ff))
    return H3TargetDiT(stack,linear('condition_proj',c.text_width,c.hidden),refiner,
                       norm('token_refiner.final_norm',c.hidden),
                       linear('video_patch_proj',96,c.hidden,torch.float32),
                       linear('audio_patch_proj',32,c.hidden,torch.float32),
                       norm('final_layer.norm',c.hidden),
                       linear('final_layer.adaln_proj.linear',c.time_width,2*c.hidden,torch.float32),
                       linear('final_layer.video_out',c.hidden,96,torch.float32),
                       linear('final_layer.audio_out',c.hidden,32,torch.float32),
                       checkpoint.get_tensor(c.prefix+'rope.inv_freq').float(),dtype).eval().requires_grad_(False)
