"""Map fused H3 checkpoint projections onto SpaghUI's native LoRA engine.

Only checkpoint-native fused A/B (or down/up) pairs are supported here.
Mount before registering DynamicVRAM so adapters share their parent layer's
residency. Never merge adapter deltas into quantized base weights.
"""
from contextlib import contextmanager
import math
from pathlib import Path


def add_lora_arguments(parser):
    parser.add_argument('--lora', action='append', default=[], metavar='FILE',
                        help='Fused H3 LoRA in models/loras, or absolute path; repeat to stack.')
    parser.add_argument('--lora-strength', action='append', type=float, default=[],
                        help='Per-LoRA strength in the same order (default 1 for every adapter).')


def resolve_loras(models_root, names, strengths=()):
    from ..values import LoraAdapter
    if strengths and len(names) != len(strengths):
        raise ValueError('Specify either no LoRA strengths, or one strength for each LoRA.')
    adapters = []
    for name, strength in zip(names, strengths or [1.] * len(names)):
        strength = float(strength)
        if not math.isfinite(strength):
            raise ValueError('LoRA strength must be finite.')
        path = (Path(models_root) / 'loras' / name).resolve()
        if path.suffix.lower() != '.safetensors' or not path.is_file():
            raise ValueError(f'LoRA file not found: {path}')
        st = path.stat()
        adapters.append(LoraAdapter(path, (st.st_mtime_ns, st.st_ctime_ns, st.st_size), strength))
    return tuple(adapters)


def checkpoint_aliases(model):
    """Preserve the exact fused QKV and gate/value row order in the checkpoint."""
    aliases = {}
    projection_names = {'attn.qkv_proj': 'attention.qkv', 'attn.out_proj': 'attention.out',
                        'mlp.fc1': 'mlp.first', 'mlp.fc2': 'mlp.second',
                        'adaln_proj.linear': 'modulation'}
    for i, _ in enumerate(model.stack.blocks):
        for source, target in projection_names.items():
            aliases[f'blocks.{i}.{source}'] = f'stack.blocks.{i}.{target}'
    for i, _ in enumerate(model.refiner):
        for source, target in projection_names.items():
            if source == 'adaln_proj.linear':
                continue
            aliases[f'token_refiner.blocks.{i}.{source}'] = f'refiner.{i}.{target.replace("mlp.", "ffn.")}'
    aliases.update({'condition_proj': 'text_in', 'video_patch_proj': 'video_in',
                    'audio_patch_proj': 'audio_in', 'final_layer.adaln_proj.linear': 'final_mod',
                    'final_layer.video_out': 'video_out', 'final_layer.audio_out': 'audio_out'})
    return aliases


@contextmanager
def mounted_loras(model, adapters, *, progress=lambda s: None, check=lambda: None):
    """Mount native residual hooks on CPU, yield extra per-token scratch width.

    Callers must remove DynamicVRAM residency before leaving this scope.
    FP8/tensorwise H3 ScaledProjection is not a native planner target yet;
    unsupported targets fail explicitly rather than silently skipping weights.
    """
    active = tuple(a for a in adapters if a.strength != 0)
    if not active:
        yield 0
        return
    from ..lora import plan_loras, mount_loras
    if any(not math.isfinite(a.strength) for a in active):
        raise ValueError('LoRA strength must be finite.')
    if any(hasattr(m, '_spagh_lora') for m in model.modules()):
        raise ValueError('LoRA adapters are already mounted on this H3 model.')
    previous = getattr(model, 'lora_aliases', None)
    model.lora_aliases = {**(previous or {}), **checkpoint_aliases(model)}
    try:
        plans, resident, scratch = plan_loras(model, active, check)
    finally:
        if previous is None:
            del model.lora_aliases
        else:
            model.lora_aliases = previous
    targets = {p.target.module for _, patches in plans for p in patches}
    hooks = []
    try:
        hooks = mount_loras(plans, 'cpu', check)
        for adapter, patches in plans:
            progress(f'LoRA {adapter.path.name}: {len(patches)} projections, strength={adapter.strength:g}')
        progress(f'LoRA CPU backing: {resident / 2**20:.1f} MiB across {len(targets)} projections')
        yield scratch
    finally:
        for hook in hooks:
            hook.remove()
        for module in targets:
            if hasattr(module, '_spagh_lora'):
                del module._spagh_lora
