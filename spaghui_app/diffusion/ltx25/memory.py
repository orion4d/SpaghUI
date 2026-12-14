"""Scoped Dynamic VRAM residency and phase telemetry for native LTX inference."""
from contextlib import contextmanager
from time import perf_counter

MIB=2**20
GIB=2**30


def tensor_result(value):
    import torch
    if not torch.isfinite(value).all(): raise ValueError('Nonfinite LTX tensor output.')
    x=value.float();return {'shape':list(x.shape),'dtype':str(value.dtype),'mean':float(x.mean()),'rms':float(x.square().mean().sqrt())}


@contextmanager
def residency(module,tag,budget,workspace,checkpoint,mode='dynamic'):
    import torch,psutil
    from ..dynamic_vram import DynamicVRAM
    from studio_log import log
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError('LTX inference requires CUDA with BF16 support.')
    if mode not in ('dynamic','resident'):raise ValueError('Unknown LTX memory mode.')
    # Validate before installing the first hook, so a partially loaded model
    # cannot leave the shared manager with orphan hooks after an invalid weight.
    for t in (*module.parameters(),*module.buffers()):
        if t.is_meta or t.device.type!='cpu':raise ValueError(f'{tag}: non-CPU checkpoint backing.')
    class MeteredVRAM(DynamicVRAM):
        uploaded=0
        def ensure(self,unit,reserve=0):
            previous=unit.loaded
            super().ensure(unit,reserve)
            if unit.loaded and not previous:self.uploaded+=unit.size
    proc=psutil.Process();start=perf_counter();last=0.
    min_free=torch.cuda.mem_get_info(0)[0];max_ram=proc.memory_info().rss
    # Peak counters are per phase, not additive. The server serializes jobs.
    torch.cuda.reset_peak_memory_stats(0)
    def sample_metrics(force=False):
        nonlocal last,min_free,max_ram
        now=perf_counter()
        if force or now-last>=.2:
            last=now;min_free=min(min_free,torch.cuda.mem_get_info(0)[0]);max_ram=max(max_ram,proc.memory_info().rss)
    def check():
        checkpoint();sample_metrics()
    def available():
        free,_=torch.cuda.mem_get_info(0)
        reserved=torch.cuda.memory_reserved(0);allocated=torch.cuda.memory_allocated(0)
        free+=max(0,reserved-allocated)-384*MIB
        if budget:free=min(free,int(budget*GIB)-allocated-384*MIB)
        return max(0,free)
    mem=MeteredVRAM('cuda:0',available);status='aborted'
    try:
        mem.add(tag,module)
        if mode=='resident':
            base,groups=mem.models[tag]
            need=workspace+base.size+sum(g.size for g in groups)
            if available()<need:raise ValueError(f'{tag}: Full GPU requires {need/GIB:.2f} GiB free under the selected budget.')
        mem.activate(tag,workspace,check)
        yield
        status='ok'
    except torch.cuda.OutOfMemoryError as exc:
        raise ValueError(f'{tag}: out of VRAM. Reduce dimensions or raise the budget; all phase weights will be released.') from exc
    finally:
        import sys
        failed=sys.exc_info()[0] is not None
        try:
            # Measure before freeing the phase. No synchronization after a failed kernel.
            sample_metrics(True)
            row={'phase':tag,'status':status,'seconds':round(perf_counter()-start,3),
                 'peak_allocated_mib':round(torch.cuda.max_memory_allocated(0)/MIB,1),
                 'peak_reserved_mib':round(torch.cuda.max_memory_reserved(0)/MIB,1),
                 'sampled_min_free_mib':round(min_free/MIB,1),'sampled_max_rss_mib':round(max_ram/MIB,1),
                 'weight_upload_mib':round(mem.uploaded/MIB,1)}
            log.debug('LTX phase %s · %s · %.2fs · peak allocated %.0f MiB · peak reserved %.0f MiB · sampled min free %.0f MiB · sampled max RSS %.0f MiB · weight uploads %.0f MiB',tag,status,row['seconds'],row['peak_allocated_mib'],row['peak_reserved_mib'],row['sampled_min_free_mib'],row['sampled_max_rss_mib'],row['weight_upload_mib'])
        except Exception as exc:
            log.warning('LTX phase telemetry unavailable for %s: %s',tag,str(exc)[:200])
        finally:
            try:
                mem.remove(tag)
                torch.cuda.empty_cache()
            except Exception as exc:
                if not failed:raise
                log.warning('LTX phase cleanup after error: %s',str(exc)[:200])
