"""One SDXL weight set, owned by the active SDXL checkpoint only."""
from dataclasses import dataclass, field
import gc

import psutil

from diffusion.values import QwenCheckpoint

GIB = 1024 ** 3


@dataclass(frozen=True)
class SDXLSession(QwenCheckpoint):
    # This descriptor is only passed to an SDXL operation, never to the graph.
    cpu_weights: dict = field(default_factory=dict, compare=False, repr=False)


def prepare(runtime, spec, checkpoint):
    """Reuse offloaded components while the runtime is processing SDXL."""
    previous = runtime.models
    weights = previous.cpu_weights if isinstance(previous, SDXLSession) else {}
    active = SDXLSession(spec.kind, spec.path, spec.signature, spec.vram_gib, spec.ram_gib,
                         spec.loras, spec.memory_mode, weights)
    limit = spec.ram_gib * GIB

    def check():
        checkpoint()
        # Reclaim our inactive modules before the runtime checks its RAM limit.
        if weights and ((limit and runtime.process.memory_info().rss > limit)
                        or psutil.virtual_memory().available < 2 * GIB):
            weights.clear()
            gc.collect()

    return active, check
