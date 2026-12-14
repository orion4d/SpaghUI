"""Bind standard model-only LoRA pairs to native LTX checkpoint projections.

Plan from the checkpoint header, then bind only the projections belonging to
one residency phase. The shared SpaghUI LoRA engine validates factors and
mounts residual hooks; neither dense nor packed base weights are rewritten.
"""
from contextlib import contextmanager
from dataclasses import dataclass
from math import isfinite

TOKEN_CHUNK = 1024


@dataclass(frozen=True)
class Factor:
    name: str
    down: str
    up: str
    scale: float
    in_features: int
    out_features: int
    rank: int

    @property
    def scratch_width(self):
        return self.rank + self.in_features + self.out_features


def stage_for(name):
    for kind in ('video', 'audio'):
        if name.startswith(kind + '_embeddings_connector.'):
            return kind
    return 'dit'


def check_adapter(adapter):
    if not isfinite(adapter.strength):
        raise ValueError(f'LoRA {adapter.path.name}: strength must be finite.')
    stamp = adapter.path.stat()
    if (stamp.st_mtime_ns, stamp.st_ctime_ns, stamp.st_size) != adapter.signature:
        raise ValueError(f'LoRA {adapter.path.name} changed; reselect it and run again.')


def plan(checkpoint, prefix, adapters, check):
    """Use the native planner with shape-only meta projections, not model weights.

    This checks every adapter before any LTX GPU sampling phase and records
    names rather than references to loaded models. It is safe to reuse the
    immutable plan for both passes. Connector factors are routed separately.
    """
    from torch import nn
    from safetensors import safe_open
    from ..lora import PAIR_SUFFIX, plan_loras
    active = tuple(a for a in adapters if a.strength != 0)
    if not active:
        return ()
    for adapter in active:
        check(); check_adapter(adapter)
        # Do not silently accept a mixed LoRA/LoHa/DoRA/other patch file.
        # A model-only stack must contain standard paired projections.
        with safe_open(str(adapter.path), framework='pt', device='cpu') as sf:
            keys = set(sf.keys())
            stems = {m.group(1) for key in keys if (m := PAIR_SUFFIX.fullmatch(key))}
            bad = sorted(k for k in keys if not PAIR_SUFFIX.fullmatch(k)
                         and not (k.endswith('.alpha') and k[:-6] in stems))
            if bad or not stems:
                raise ValueError(f'LoRA {adapter.path.name}: unsupported model-only adapter tensors: {bad[:5]}')
            # Native planner ignores text encoder pairs by design. LTX must
            # reject those explicitly rather than claim they were applied.
            from ..lora import target_name, TEXT_PREFIXES
            if any(target_name(stem).startswith(TEXT_PREFIXES) for stem in stems):
                raise ValueError(f'LoRA {adapter.path.name}: text-encoder adapters are not supported by the model-only stack.')
    catalog = nn.Module()
    catalog.layers = nn.ModuleList()
    catalog.lora_aliases = {}
    names = {}
    for key in sorted(checkpoint.keys()):
        if not key.startswith(prefix) or not key.endswith('.weight'):
            continue
        check()
        sl = checkpoint.get_slice(key)
        dims = sl.get_shape()
        if len(dims) != 2 or not all(dims) or sl.get_dtype() not in ('I8','F16','BF16','F32','F64'):
            continue
        name = key[len(prefix):-7]
        module = nn.Linear(dims[1], dims[0], bias=False, device='meta')
        index = f'layers.{len(catalog.layers)}'
        catalog.layers.append(module)
        names[module] = name
        for alias in (name, 'model.' + name, 'lora_transformer_' + name.replace('.', '_')):
            if alias in catalog.lora_aliases and catalog.lora_aliases[alias] != index:
                raise ValueError(f'Ambiguous LTX LoRA projection alias: {alias}')
            catalog.lora_aliases[alias] = index
    native, _, _ = plan_loras(catalog, active, check)
    result = []
    for adapter, patches in native:
        check_adapter(adapter)
        factors = []
        seen = set()
        with safe_open(str(adapter.path), framework='pt', device='cpu') as sf:
            for p in patches:
                module = p.target.module
                name = names[module]
                if name in seen or not isfinite(p.scale):
                    raise ValueError(f'LoRA {adapter.path.name}: duplicate projection or invalid scale: {name}')
                seen.add(name)
                rank = sf.get_slice(p.down).get_shape()[0]
                factors.append(Factor(name,p.down,p.up,p.scale,module.in_features,module.out_features,rank))
        check_adapter(adapter)
        result.append((adapter, tuple(factors)))
    return tuple(result)


def phase_plan(plans, phase):
    return tuple((adapter, selected) for adapter, factors in plans
                 if (selected := tuple(f for f in factors if stage_for(f.name) == phase)))


def chunked_residual(factors):
    """Use the shared residual math in bounded token slices for LTX video grids."""
    from ..lora import add_residuals
    apply = add_residuals(factors)
    def hook(module, args, kwargs, output):
        x = args[0]
        if x.ndim < 2 or x.shape[-2] <= TOKEN_CHUNK:
            return apply(module,args,kwargs,output)
        for start in range(0,x.shape[-2],TOKEN_CHUNK):
            end = start + TOKEN_CHUNK
            apply(module,(x[...,start:end,:],*args[1:]),kwargs,output[...,start:end,:])
        return output
    return hook


def workspace_bytes(tokens, scratch_width):
    return 4 * min(tokens,TOKEN_CHUNK) * scratch_width


@contextmanager
def mounted(model, plans, phase, prefix, check):
    """CPU-backed native residuals; release only after DynamicVRAM exits."""
    selected = phase_plan(plans, phase)
    if not selected:
        yield 0
        return
    from ..lora import Patch, Projection, mount_loras, projections
    from studio_log import log
    targets = {}
    for projection in projections(model).values():
        module = projection.module
        key = getattr(module, '_ltx_checkpoint_name', None)
        if key is not None and key.startswith(prefix):
            name = key[len(prefix):]
            if name in targets and targets[name] is not module:
                raise ValueError(f'Duplicate native LTX projection: {name}')
            targets[name] = module
    native = []
    patched = set()
    scratch = 0
    for adapter, factors in selected:
        check(); check_adapter(adapter)
        patches = []
        for f in factors:
            module = targets.get(f.name)
            if module is None or (module.in_features,module.out_features) != (f.in_features,f.out_features):
                raise ValueError(f'LoRA {adapter.path.name}: unsupported native LTX projection {f.name}')
            if hasattr(module,'_spagh_lora'):
                raise ValueError(f'LoRA already mounted on {f.name}')
            patches.append(Patch(Projection(module,0,f.out_features),f.down,f.up,f.scale))
            patched.add(module)
            scratch = max(scratch,f.scratch_width)
        native.append((adapter,patches))
    hooks = []
    try:
        hooks = mount_loras(native,'cpu',check)
        # Preserve the shared storage/ordering, but bound the scratch space of
        # residual matmuls. LTX uses GELU, not the fused SwiGLU projection.
        from collections import defaultdict
        factors_by_module = defaultdict(list)
        for _, patches in native:
            for patch in patches:
                factors_by_module[patch.target.module].append((patch.target.offset,patch.scale))
        for hook in hooks:
            hook.remove()
        hooks = []
        for module, factors in factors_by_module.items():
            hooks.append(module.register_forward_hook(chunked_residual(factors),with_kwargs=True))
        for adapter, patches in native:
            check_adapter(adapter)
            log.info('LTX-2.5 · LoRA %s · %s · %d projections · strength %g',
                     adapter.path.name,phase,len(patches),adapter.strength)
        yield scratch
    finally:
        for hook in hooks:
            hook.remove()
        for module in patched:
            if hasattr(module,'_spagh_lora'):
                del module._spagh_lora
