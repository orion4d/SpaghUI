"""Native H3 building blocks with bounded inference temporaries."""
import os
from functools import lru_cache
import torch
from torch import nn
from torch.nn import functional as F

from ..convrot import ConvRotLinear
from .checkpoint import quant_config, GROUPED_INT8_BITS


class ScaledProjection(nn.Module):
    def __init__(self, weight, scale, bias=None):
        super().__init__()
        self.out_features, self.in_features = weight.shape
        if scale.dtype != torch.float32 or tuple(scale.shape) not in {(), (1,), (1,1), (self.out_features,), (self.out_features,1)}:
            raise ValueError("Unsupported scaled projection layout.")
        self.register_buffer("weight", weight)
        self.register_buffer("scale", scale.reshape(-1,1))
        self.register_buffer("bias", bias)

    def forward(self, x):
        weight = (self.weight.float() * self.scale).to(x.dtype)
        return F.linear(x, weight, None if self.bias is None else self.bias.to(x.dtype))


def load_projection(checkpoint, name, device="cpu", dtype=torch.bfloat16):
    keys = set(checkpoint.keys())
    weight_key, bias_key, quant_key = (name+s for s in (".weight", ".bias", ".comfy_quant"))
    if quant_key in keys:
        cfg = quant_config(checkpoint, quant_key)
        kind = cfg["format"]
        params = cfg.get("params", {})
        if not isinstance(params, dict):
            raise ValueError(f"Invalid quantization parameters: {name}")
        if kind == "int8_tensorwise" and cfg.get("convrot", params.get("convrot", False)):
            return ConvRotLinear.from_checkpoint(checkpoint, name).to(device)
        if kind in GROUPED_INT8_BITS:
            from .grouped_int8 import GroupedInt8Linear
            return GroupedInt8Linear.from_checkpoint(checkpoint, name, cfg).to(device)
        expected = {"int8_tensorwise": torch.int8, "float8_e4m3fn": torch.float8_e4m3fn,
                    "float8_e5m2": torch.float8_e5m2}.get(kind)
        if expected is None:
            raise ValueError(f"H3 does not yet support {kind}: {name}")
        w = checkpoint.get_tensor(weight_key)
        if w.ndim != 2 or w.dtype != expected:
            raise ValueError(f"Unexpected packed weight: {name}")
        b = checkpoint.get_tensor(bias_key) if bias_key in keys else None
        if b is not None and (not b.is_floating_point() or b.shape != (w.shape[0],)):
            raise ValueError(f"Invalid projection bias: {name}")
        return ScaledProjection(w, checkpoint.get_tensor(name+".weight_scale"), b).to(device)
    w = checkpoint.get_tensor(weight_key)
    b = checkpoint.get_tensor(bias_key) if bias_key in keys else None
    if w.ndim != 2 or not w.is_floating_point() or w.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError(f"Unsupported dense weight: {name}")
    if b is not None and (not b.is_floating_point() or b.shape != (w.shape[0],)):
        raise ValueError(f"Invalid projection bias: {name}")
    with torch.device("meta"):
        projection = nn.Linear(w.shape[1], w.shape[0], bias=b is not None)
    projection.weight = nn.Parameter(w.to(device=device, dtype=dtype), requires_grad=False)
    if b is not None:
        projection.bias = nn.Parameter(b.to(device=device, dtype=dtype), requires_grad=False)
    return projection


def interpolate_curve(table, times):
    """Linear interpolation on the evenly spaced [0,1] AdaLN basis grid."""
    if table.ndim != 2 or table.shape[0] < 2 or times.ndim != 1:
        raise ValueError("Invalid H3 time curve.")
    if not bool(torch.isfinite(times).all()) or bool(((times < 0) | (times > 1)).any()):
        raise ValueError("H3 time values must lie in [0,1].")
    pos = times.to(device=table.device, dtype=torch.float32) * (table.shape[0]-1)
    i = pos.floor().long()
    j = (i+1).clamp_max(table.shape[0]-1)
    return torch.lerp(table[i].float(), table[j].float(), (pos-i).unsqueeze(-1))


def rotate_half(x, angles):
    """Partial split-half rotary embedding. Angles are [tokens, pairs]."""
    if angles.ndim != 2 or angles.shape[0] != x.shape[0] or 2*angles.shape[1] > x.shape[-1]:
        raise ValueError("Incompatible H3 rotary angles.")
    d = angles.shape[1]
    cos = angles.cos().to(x.dtype).unsqueeze(1)
    sin = angles.sin().to(x.dtype).unsqueeze(1)
    a, b = x[..., :d], x[..., d:2*d]
    return torch.cat((a*cos-b*sin, b*cos+a*sin, x[..., 2*d:]), dim=-1)


# Bound transient projection and normalization buffers independently of sequence length.
# Rows per projection/SwiGLU tile. ComfyUI runs whole-sequence projections;
# larger tiles mean fewer, larger GEMMs at the cost of some activation memory.
_chunk = os.environ.get('SPAGHUI_H3_TOKEN_CHUNK', '1024').strip()
TOKEN_CHUNK = max(256, min(65536, int(_chunk))) if _chunk.isdigit() else 1024
HEAD_CHUNK = 2
# Attention runs over several heads per kernel call when their transient output and
# kernel buffers fit this budget (all K/V groups are allocated before attention anyway).
HEAD_GROUP_BYTES = 512 * 2**20


def head_group(heads, n, head_dim, itemsize):
    """Heads per attention call: HEAD_CHUNK at least, more while the budget allows."""
    limit = max(1, (2**31-1)//(n*head_dim))
    override = os.environ.get('SPAGHUI_H3_HEAD_GROUP', 'auto').strip().lower()
    if override.isdigit() and int(override) > 0:
        return max(1, min(int(override), heads, limit))
    # Per head: the call's output plus the kernel's quantized copies of Q/K/V.
    per_head = 3 * n * head_dim * itemsize
    return max(1, min(heads, limit, max(HEAD_CHUNK, HEAD_GROUP_BYTES // max(1, per_head))))


class PreparedRotary:
    """Rotary angles of one forward pass; the fused-kernel table is built once for all blocks."""
    def __init__(self, angles):
        self.angles = angles
        self._tables = {}

    def table(self, dtype):
        table = self._tables.get(dtype)
        if table is None:
            c, s = self.angles.cos(), self.angles.sin()
            table = torch.stack((c, -s, s, c), dim=-1).reshape(
                1, len(self.angles), 1, self.angles.shape[1], 2, 2).to(dtype)
            self._tables[dtype] = table
        return table


def row_spans(row_ids, rows):
    """Contiguous runs of equal modulation rows, read from the device once per forward pass."""
    ids = row_ids.detach().cpu().tolist()
    if ids and (min(ids) < 0 or max(ids) >= rows):
        raise ValueError("Invalid H3 modulation row range.")
    spans = []
    start = 0
    for i in range(1,len(ids)+1):
        if i == len(ids) or ids[i] != ids[start]:
            spans.append((start,i,ids[start]))
            start = i
    return spans


def token_spans(length):
    for start in range(0, length, TOKEN_CHUNK):
        yield start, min(start + TOKEN_CHUNK, length)


@lru_cache(maxsize=8)
def kitchen_attention(device):
    """Use the installed Kitchen kernel only when its device probe succeeds."""
    if device.type != 'cuda' or os.environ.get('SPAGHUI_H3_ATTENTION', 'auto').lower() == 'sdpa':
        return None
    try:
        import comfy_kitchen as ck
    except ImportError:
        return None
    available = getattr(ck, 'int8_attention_is_available', None)
    op = getattr(ck, 'int8_attention', None)
    return op if callable(available) and callable(op) and available(device) else None


def attention_backend(device):
    return 'Comfy Kitchen INT8' if kitchen_attention(torch.device(device)) else 'PyTorch SDPA'


def global_attention(q, k, v, kitchen=None):
    """All keys are visible to every query; never allocate a full quadratic score matrix."""
    if kitchen is not None:
        return kitchen(q, k, v)
    if not q.is_cuda:
        return F.scaled_dot_product_attention(q, k, v, dropout_p=0.)
    from torch.nn.attention import SDPBackend, sdpa_kernel
    # Do not let SDPA silently choose the quadratic math backend on long video.
    try:
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
            return F.scaled_dot_product_attention(q, k, v, dropout_p=0.)
    except RuntimeError as exc:
        if 'no available kernel' not in str(exc).lower() and 'no viable backend' not in str(exc).lower():
            raise
    return bounded_math_attention(q, k, v)


def bounded_math_attention(q, k, v):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    # Bounded exact fallback: split queries only, retaining the entire K/V sequence.
    # Account for FP32 scores and their softmax working buffers.
    query_chunk = max(1, min(256, (32 * 2**20) // (4 * q.shape[1] * k.shape[-2])))
    output = torch.empty_like(q)
    with sdpa_kernel(SDPBackend.MATH):
        for a in range(0, q.shape[-2], query_chunk):
            b = min(a + query_chunk, q.shape[-2])
            output[..., a:b, :].copy_(F.scaled_dot_product_attention(q[..., a:b, :], k, v, dropout_p=0.))
    return output


@lru_cache(maxsize=8)
def kitchen_rope(device):
    if device.type != 'cuda':
        return None
    try:
        import comfy_kitchen as ck
    except ImportError:
        return None
    fused = getattr(ck, 'rms_rope_split_half_', None)
    return fused if callable(fused) else None


def normalize_qk(q, k, q_norm, k_norm, angles, table=None):
    """Q/K are small views into a fresh projected tile; use Kitchen in-place where supported.

    ``table``: optional callable returning this tile's prebuilt fused-RoPE table."""
    if angles is not None and angles.shape[1] and not torch.is_grad_enabled() and q_norm.eps == k_norm.eps:
        fused = kitchen_rope(q.device)
        if fused is not None:
            if table is not None:
                table = table()
            else:
                c, s = angles.cos(), angles.sin()
                table = torch.stack((c, -s, s, c), dim=-1).reshape(1, len(angles), 1, angles.shape[1], 2, 2).to(q.dtype)
            # The API accepts [B,S,H,D] and an explicit partial rotation width.
            fused(q.unsqueeze(0), k.unsqueeze(0), table, q_norm.weight, k_norm.weight,
                  epsilon=q_norm.eps, rot_dim=2*angles.shape[1])
            return q, k
    q, k = q_norm(q), k_norm(k)
    if angles is not None:
        q, k = rotate_half(q, angles), rotate_half(k, angles)
    return q, k


class PackedAttention(nn.Module):
    def __init__(self, qkv, out, q_norm, k_norm, heads):
        super().__init__()
        self.qkv, self.out, self.q_norm, self.k_norm = qkv, out, q_norm, k_norm
        self.heads = heads
        self.head_dim = q_norm.normalized_shape[0]
        if (qkv.out_features != 3*heads*self.head_dim or out.in_features != heads*self.head_dim
                or out.out_features != qkv.in_features):
            raise ValueError("Inconsistent H3 attention projections.")

    def forward(self, x, angles=None, *, prepared_tiles=None):
        n = len(x)
        rotary = angles if isinstance(angles, PreparedRotary) else None
        if rotary is not None:
            angles = rotary.angles
        # Q is also the final attention output. K/V are independently owned by
        # head group, so completed groups release their backing storage early.
        group = head_group(self.heads, n, self.head_dim, x.element_size())
        head_spans = [(a, min(a+group,self.heads)) for a in range(0,self.heads,group)]
        q = x.new_empty((self.heads,n,self.head_dim))
        kv = [(x.new_empty((b-a,n,self.head_dim)), x.new_empty((b-a,n,self.head_dim)))
              for a,b in head_spans]
        # Consume normalization/AdaLN one tile at a time; don't allocate an
        # additional full-size normalized stream for the attention projection.
        tiles = ((a,b,x[a:b]) for a,b in token_spans(n)) if prepared_tiles is None else prepared_tiles
        for a,b,z in tiles:
            tile = self.qkv(z).reshape(b-a,3,self.heads,self.head_dim)
            qt,kt = normalize_qk(tile[:,0],tile[:,1],self.q_norm,self.k_norm,
                                 None if angles is None else angles[a:b],
                                 None if rotary is None else (lambda a=a,b=b,t=tile.dtype: rotary.table(t)[:,a:b]))
            q[:,a:b].copy_(qt.transpose(0,1))
            for i,(h0,h1) in enumerate(head_spans):
                kv[i][0][:,a:b].copy_(kt[:,h0:h1].transpose(0,1))
                kv[i][1][:,a:b].copy_(tile[:,2,h0:h1].transpose(0,1))
            del tile,qt,kt,z
        del tiles
        kernel = kitchen_attention(x.device) if self.head_dim <= 256 and n*self.head_dim < 2**31 else None
        # Each head still sees the entire sequence. No context windowing.
        for i,(a,b) in enumerate(head_spans):
            k,v = kv[i]
            result = global_attention(q[a:b].unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), kernel)
            q[a:b].copy_(result[0])
            kv[i] = None
            del k,v,result
        del kv
        output = x.new_empty((n,self.out.out_features))
        for a,b in token_spans(n):
            output[a:b].copy_(self.out(q[:,a:b].transpose(0,1).reshape(b-a,-1)))
        return output


class FeedForward(nn.Module):
    def __init__(self, first, second, *, chunked=False):
        super().__init__()
        self.chunked = chunked
        if first.out_features != second.in_features*2 or first.in_features != second.out_features:
            raise ValueError("Inconsistent H3 SwiGLU projections.")
        self.first, self.second = first, second

    def _tile(self, x):
        pair = self.first(x)
        if isinstance(self.second, ConvRotLinear):
            return self.second(pair, input_act="swiglu")
        gate, value = pair.chunk(2, dim=-1)
        return self.second(F.silu(gate)*value)

    def forward(self, x):
        if not self.chunked or x.ndim != 2 or len(x) <= TOKEN_CHUNK:
            return self._tile(x)
        output = x.new_empty((len(x), self.second.out_features))
        for a, b in token_spans(len(x)):
            output[a:b].copy_(self._tile(x[a:b]))
        return output


class ModulatedBlock(nn.Module):
    """One AV DiT block. Modulation row IDs are supplied by the reference layout builder."""
    def __init__(self, norm1, norm2, attention, mlp, modulation, hidden, *, pruned):
        super().__init__()
        self.norm1, self.norm2 = norm1, norm2
        self.attention, self.mlp, self.modulation = attention, mlp, modulation
        self.hidden, self.pruned = hidden, pruned
        if modulation.out_features != 18*hidden:
            raise ValueError("Expected six AdaLN vectors for each of three modalities.")

    def forward(self, x, time_basis, row_ids, angles=None, spans=None):
        if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] != self.hidden:
            raise ValueError("Invalid H3 hidden rows.")
        if row_ids.ndim != 1 or row_ids.shape[0] != x.shape[0] or row_ids.dtype != torch.long:
            raise ValueError("Invalid H3 modulation row IDs.")
        basis = time_basis if self.pruned else F.silu(time_basis)
        # Only the small timestep/modality table is computed by the projection.
        basis = basis.to(self.modulation.weight.dtype) if isinstance(self.modulation, nn.Linear) else basis.to(x.dtype)
        vectors = self.modulation(basis).reshape(-1,6,self.hidden).to(x.dtype)
        # Group equal rows by contiguous runs to avoid expanding the table to [tokens,6,hidden].
        # The stack passes the runs it read once; a lone block reads them itself.
        if spans is None:
            spans = row_spans(row_ids, vectors.shape[0])
        # Normalization and AdaLN operate on fresh tiles, preserving the caller's
        # input and avoiding full-stream FP32 RMSNorm and torch.cat temporaries.
        def tiles():
            for a,b,row in spans:
                for i,j in token_spans(b-a):
                    yield a+i,a+j,row
        def prepared_tiles():
            for a,b,row in tiles():
                z = self.norm1(x[a:b])
                z.mul_(1+vectors[row,1]).add_(vectors[row,0])
                yield a,b,z
                del z
        delta = self.attention(x, angles, prepared_tiles=prepared_tiles())
        for a,b,row in tiles():
            delta[a:b].mul_(vectors[row,2]).add_(x[a:b])
        # Attention's fresh output is now the residual stream. MLP remains
        # token-local, so no full-stream MLP input, gate or activation is needed.
        for a,b,row in tiles():
            z = self.norm2(delta[a:b])
            z.mul_(1+vectors[row,4]).add_(vectors[row,3])
            update = self.mlp(z)
            update.mul_(vectors[row,5]).add_(delta[a:b])
            delta[a:b].copy_(update)
            del z,update
        return delta


def load_block(checkpoint, config, index, *, device="cpu", dtype=torch.bfloat16, eps=1e-5, qk_eps=1e-5):
    """Load one checkpoint DiT block; no global model allocation."""
    if not 0 <= index < config.layers:
        raise ValueError("Invalid H3 block index.")
    base = config.prefix + f"blocks.{index}."
    def projection(name, *, compute_dtype=dtype):
        return load_projection(checkpoint, base+name, device, compute_dtype)
    def norm(name, dim, epsilon):
        weight = checkpoint.get_tensor(base+name+".weight")
        if tuple(weight.shape) != (dim,) or not weight.is_floating_point():
            raise ValueError(f"Invalid H3 norm: {base+name}")
        layer = nn.RMSNorm(dim, eps=epsilon, device="meta")
        layer.weight = nn.Parameter(weight.to(device=device,dtype=dtype),requires_grad=False)
        return layer
    attention = PackedAttention(projection("attn.qkv_proj"),projection("attn.out_proj"),
                                norm("attn.q_norm",config.head_dim,qk_eps),norm("attn.k_norm",config.head_dim,qk_eps),config.heads)
    mlp = FeedForward(projection("mlp.fc1"),projection("mlp.fc2"),chunked=True)
    if (attention.qkv.in_features != config.hidden or mlp.first.in_features != config.hidden
            or mlp.second.in_features != config.ffn):
        raise ValueError("H3 block dimensions disagree with the checkpoint configuration.")
    modulation = projection("adaln_proj.linear",compute_dtype=torch.float32 if config.time_grid is not None else dtype)
    if modulation.in_features != config.time_width:
        raise ValueError("Unexpected H3 modulation input width.")
    return ModulatedBlock(norm("norm1",config.hidden,eps),norm("norm2",config.hidden,eps),attention,mlp,
                          modulation,config.hidden,pruned=config.time_grid is not None).eval().requires_grad_(False)
