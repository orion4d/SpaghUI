"""CPU-backed H3 DiT block stack, using SpaghUI's existing residency manager.

The token refiner, reference layout and final modulation live in the model module.
"""
from contextlib import contextmanager

import torch
from torch import nn

from ..dynamic_vram import DynamicVRAM
from .checkpoint import inspect_dit
from .layers import load_block, interpolate_curve, row_spans, PreparedRotary


class StackInput:
    """Hand off the packed stream without keeping it alive in nn.Module's call arguments."""
    __slots__ = ("_rows",)

    def __init__(self, rows):
        self._rows = rows

    def take(self):
        rows = self._rows
        del self._rows
        return rows


class H3BlockStack(nn.Module):
    def __init__(self, config, blocks, time_table):
        super().__init__()
        if len(blocks) != config.layers or not blocks:
            raise ValueError("Incomplete H3 block stack.")
        if config.time_grid is None or tuple(time_table.shape) != (config.time_grid, config.time_width):
            raise ValueError("MiniMax H3 requires a pruned AdaLN table.")
        self.config = config
        self.blocks = nn.ModuleList(blocks)
        self.register_buffer("time_table", time_table)

    def forward(self, rows, times, row_ids, angles, *, check=lambda: None, progress=lambda index, total: None):
        if isinstance(rows, StackInput):
            rows = rows.take()
        if rows.ndim != 2 or rows.shape[1] != self.config.hidden:
            raise ValueError("Invalid H3 trunk input.")
        basis = interpolate_curve(self.time_table, times)
        # Identical for every block: read the modulation runs from the device once
        # (no per-block GPU->CPU synchronization) and build the RoPE table once.
        spans = row_spans(row_ids, 3 * basis.shape[0])
        rotary = None if angles is None else PreparedRotary(angles)
        for index, block in enumerate(self.blocks):
            check()
            rows = block(rows, basis, row_ids, rotary, spans=spans)
            progress(index + 1, len(self.blocks))
        del rotary
        return rows


def load_stack(checkpoint, *, dtype=torch.bfloat16, check=lambda: None, progress=lambda index,total: None):
    config = inspect_dit(checkpoint)
    if config.time_grid is None or config.gate_compress or config.pdd_steps != 1:
        raise ValueError("The H3 trunk supports pruned AdaLN, uncompressed gates and PDD=1 only.")
    table = checkpoint.get_tensor(config.prefix+"adaln_t_table").to(device="cpu", dtype=torch.float32)
    blocks = []
    for index in range(config.layers):
        check()
        blocks.append(load_block(checkpoint, config, index, device="cpu", dtype=dtype))
        progress(index + 1, config.layers)
    return H3BlockStack(config, blocks, table).eval().requires_grad_(False)


@contextmanager
def stack_residency(stack, *, device, available, workspace, check=lambda: None):
    """Use native layer hooks; always remove hooks and park weights on exit.

    Standalone residency helper for isolated component tests. Graph execution
    uses the shared application runtime manager.
    """
    memory = DynamicVRAM(str(device), available)
    name = "minimax_h3_trunk"
    memory.add(name, stack)
    try:
        memory.activate(name, workspace, check)
        yield memory
    finally:
        memory.remove(name)
