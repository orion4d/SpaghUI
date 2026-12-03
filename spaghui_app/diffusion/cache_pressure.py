"""Release unused CUDA allocator blocks before Windows pages them into shared RAM."""
from contextlib import contextmanager

from .dynamic_vram import layer_roots

GIB = 2 ** 30
MIB = 2 ** 20


def trim_unused(torch):
    reserved = torch.cuda.memory_reserved()
    allocated = torch.cuda.memory_allocated()
    if reserved - allocated < 512 * MIB:
        return False
    free, total = torch.cuda.mem_get_info()
    if free < GIB or reserved > total - GIB:
        torch.cuda.empty_cache()
        return True
    return False


@contextmanager
def guard(model, torch):
    # Phase changes otherwise carry fragmented CLIP/sampler allocation pools into
    # a different set of tensor shapes. Only unused allocator blocks are freed.
    torch.cuda.empty_cache()
    handles = []
    def before_layer(module, args):
        trim_unused(torch)
    try:
        for root in layer_roots(model) or [model]:
            handles.append(root.register_forward_pre_hook(before_layer))
        yield
    finally:
        for handle in handles:
            handle.remove()
        torch.cuda.empty_cache()
