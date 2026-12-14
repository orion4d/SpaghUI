"""Experimental single-token CUDA Graph replay for a fully resident Qwen.

Each autoregressive pass owns its graph, static inputs and KV cache. No RNG,
Python checkpoint, residency hook or visual prefill is captured. The same KV
slot is overwritten during warmup and validation; no token is consumed twice.
"""
from contextlib import contextmanager
from time import perf_counter
import torch
from studio_log import log


def flash_decode_backend(device, config, dtype):
    """Use Kitchen only on a supported CUDA/BF16 configuration."""
    if torch.device(device).type != 'cuda' or dtype != torch.bfloat16 or config.head not in (64,128,256):
        return None
    try:
        import comfy_kitchen as ck
        available = getattr(ck, 'flash_attention_decode_is_available', None)
        decode = getattr(ck, 'flash_attention_decode', None)
        if callable(available) and callable(decode) and available(torch.device(device)):
            return decode
    except (ImportError, OSError, RuntimeError, ValueError, NotImplementedError):
        pass
    return None


def logit_discrepancy(actual, expected):
    diff=(actual.float()-expected.float()).abs()
    bad=(diff > .08 + .02*expected.float().abs()) | ~torch.isfinite(diff)
    return (f'max_abs={diff.max().item():.5g}, mean_abs={diff.mean().item():.5g}, '
            f'mismatches={bad.sum().item()}/{diff.numel()}, '
            f'top1={actual.argmax().item()}/{expected.argmax().item()}')


def compare_logits(actual, expected, phase):
    """Strict end-to-end gate for replays of the same implementation."""
    try:
        torch.testing.assert_close(actual, expected, rtol=.02, atol=.08)
        if not torch.isfinite(actual).all().item():
            raise ValueError('Nonfinite captured logits.')
    except (AssertionError, ValueError) as exc:
        raise ValueError(f'{phase}: {logit_discrepancy(actual, expected)}') from exc


def check_flash_attention(actual, q, k, v, length):
    """Compare a single kernel on identical inputs, not two quantized towers.

    This is only called during pre-capture validation, never in the graph.
    FP32 math SDPA on the live prefix provides an independent GQA reference.
    """
    from torch.nn import functional as F
    from torch.nn.attention import sdpa_kernel, SDPBackend
    repeat=q.shape[1]//k.shape[1]
    k=k[..., :length, :].float().repeat_interleave(repeat,dim=1)
    v=v[..., :length, :].float().repeat_interleave(repeat,dim=1)
    with sdpa_kernel(SDPBackend.MATH):
        expected=F.scaled_dot_product_attention(q.float(),k,v)
    actual=actual.float()
    try:
        torch.testing.assert_close(actual,expected,rtol=.02,atol=.01)
        if not torch.isfinite(actual).all().item():
            raise ValueError('Nonfinite attention output.')
    except (AssertionError,ValueError) as exc:
        diff=(actual-expected).abs()
        raise ValueError(f'Flash attention kernel parity: max_abs={diff.max().item():.5g}, mean_abs={diff.mean().item():.5g}') from exc
    return (actual-expected).abs().max().item()


def resident_units(manager, model, device):
    if manager is None or manager.current is None:
        return None
    entry = manager.models.get(manager.current)
    if entry is None:
        return None
    units = (entry[0], *entry[1])
    if any(u.size and not u.loaded for u in units):
        return None
    if any(t.device != torch.device(device) for t in (*model.parameters(), *model.buffers())):
        return None
    return units


@contextmanager
def static_kv(caches, index, mask, *, verify_length=None):
    """Only during eager warmup/capture. Replay uses captured tensor addresses."""
    try:
        for cache in caches:
            if cache.k is None or cache.v is None:
                raise ValueError('CUDA Graph needs a prefilled KV cache.')
            cache.graph_inputs = (index, mask)
            cache.graph_verify_length = verify_length
            cache.graph_attention_error = None
        yield
    finally:
        for cache in caches:
            cache.graph_inputs = None
            cache.graph_verify_length = None


class DecodeGraph:
    def __init__(self, model, caches, manager, device):
        self.model, self.caches, self.manager = model, caches, manager
        self.device = torch.device(device)
        self.graph = self.output = None
        self.inputs = self.index = self.positions = None
        self.units = None
        self.previous_active = None
        self.attempted = False
        self.replays = 0

    def _pin(self, units):
        self.units = units
        self.previous_active = [u.active for u in units]
        for u in units:
            u.active += 1

    def close(self):
        try:
            if self.graph is not None:
                torch.cuda.synchronize(self.device)
                self.graph.reset()
        finally:
            self.graph = self.output = self.inputs = self.index = self.positions = None
            if self.units is not None:
                for unit, active in zip(self.units, self.previous_active):
                    unit.active = active
            self.units = self.previous_active = None

    def prepare(self, ids, pos, rotary, reference):
        """Called *after* one normal decode. Failure leaves its cache intact."""
        self.attempted = True
        units = resident_units(self.manager, self.model, self.device)
        if units is None:
            log.info('Ideogram 4.6 · CUDA Graph · fallback: weights not fully resident')
            return
        if rotary is None or ids.shape != (1, 1):
            return
        if min(self.manager.available(), torch.cuda.mem_get_info(self.device)[0]) < 256 * 2**20:
            log.info('Ideogram 4.6 · CUDA Graph · fallback: insufficient capture headroom')
            return
        length = self.caches[0].length
        capacity = self.caches[0].capacity
        if not 0 < length <= capacity or any(c.length != length or c.capacity != capacity for c in self.caches):
            raise ValueError('Inconsistent KV cache for CUDA Graph.')
        self._pin(units)
        started = perf_counter()
        use_flash = all(getattr(c,'flash_decode',None) is not None for c in self.caches)
        backend = 'Kitchen Flash Decode' if use_flash else 'masked SDPA'
        log.info('Ideogram 4.6 · CUDA Graph · checking %s',backend)
        saved = []
        try:
            # Preserve the eager slot even if an experimental kernel produces
            # slightly different intermediate activations or capture fails.
            saved = [(c.k[..., length-1:length, :].clone(), c.v[..., length-1:length, :].clone()) for c in self.caches]
            # Unused keys and values must be finite even under a boolean mask.
            for cache in self.caches:
                cache.k[..., length:, :].zero_()
                cache.v[..., length:, :].zero_()
            self.inputs = (ids.clone(), pos.clone(), tuple(r.clone() for r in rotary))
            self.index = torch.tensor([length - 1], device=self.device, dtype=torch.long)
            self.positions = torch.arange(capacity, device=self.device)
            static_ids, static_pos, static_rope = self.inputs
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            def forward(verify_length=None):
                allowed = (self.positions <= self.index).view(1, 1, 1, capacity)
                with static_kv(self.caches, self.index, allowed, verify_length=verify_length):
                    return self.model.decode_step(static_ids, static_pos, self.caches, [], lambda: None,
                                                  rope_values=static_rope, pinned=True)
            # Check every Flash kernel against FP32 SDPA with identical inputs.
            # In a 36-layer INT8 tower even small BF16 rounding differences
            # can cross quantization boundaries, so cross-backend final logits
            # are a diagnostic, not a test of CUDA replay fidelity.
            with torch.cuda.stream(stream):
                if use_flash:
                    validated = forward(verify_length=length)
                    errors = [c.graph_attention_error for c in self.caches]
                    if any(e is None for e in errors):
                        raise ValueError('Flash attention validation did not cover every layer.')
                    log.info('Ideogram 4.6 · CUDA Graph · Flash/FP32 attention parity · %d layers · max_abs=%.5g',len(errors),max(errors))
                    del validated
                forward()
                static_reference = forward().clone()
            torch.cuda.current_stream(self.device).wait_stream(stream)
            torch.cuda.synchronize(self.device)
            if use_flash:
                if not torch.isfinite(static_reference).all().item():
                    raise ValueError('Nonfinite Flash decoder logits.')
                log.info('Ideogram 4.6 · CUDA Graph · Flash/SDPA logits (different kernels): %s',logit_discrepancy(static_reference,reference))
            else:
                compare_logits(static_reference, reference, 'static/eager parity')
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.output = forward()
            self.graph.replay()
            torch.cuda.synchronize(self.device)
            compare_logits(self.output, static_reference, 'replay/static parity')
            if not use_flash:
                compare_logits(self.output, reference, 'replay/eager parity')
            # Verify that a different token, rotary position and cache index
            # actually reach the captured kernels. Preserve the real eager
            # history; the synthetic probe never advances any Python length.
            if length < capacity:
                from .magic_prompt import rope
                for cache,(k,v) in zip(self.caches,saved):
                    cache.k[...,length-1:length,:].copy_(k)
                    cache.v[...,length-1:length,:].copy_(v)
                static_ids.copy_((ids+1)%self.model.tower.config.vocab)
                static_pos.copy_(pos+1)
                for dst,src in zip(static_rope,rope(pos+1,self.model.tower.config,rotary[0].dtype)):
                    dst.copy_(src)
                self.index.fill_(length)
                try:
                    next_reference=forward(verify_length=length+1 if use_flash else None).clone()
                    next_slots=[(c.k[...,length:length+1,:].clone(),c.v[...,length:length+1,:].clone()) for c in self.caches]
                    # Poison the synthetic slot to ensure replay really writes it.
                    for c in self.caches:
                        c.k[...,length:length+1,:].zero_();c.v[...,length:length+1,:].zero_()
                    self.graph.replay()
                    torch.cuda.synchronize(self.device)
                    compare_logits(self.output,next_reference,'replay/next position parity')
                    for c,(k,v) in zip(self.caches,next_slots):
                        torch.testing.assert_close(c.k[...,length:length+1,:],k,rtol=.02,atol=.01)
                        torch.testing.assert_close(c.v[...,length:length+1,:],v,rtol=.02,atol=.01)
                    log.info('Ideogram 4.6 · CUDA Graph · next-position logits and KV checked')
                finally:
                    for c in self.caches:
                        c.k[...,length:length+1,:].zero_();c.v[...,length:length+1,:].zero_()
                    static_ids.copy_(ids);static_pos.copy_(pos)
                    for dst,src in zip(static_rope,rotary):dst.copy_(src)
                    self.index.fill_(length-1)
            if self.manager.available() <= 0 or torch.cuda.mem_get_info(self.device)[0] < 128 * 2**20:
                raise RuntimeError('Insufficient physical memory after capture.')
        except (RuntimeError, ValueError, AssertionError, NotImplementedError) as exc:
            # A failed CUDA capture can leave an unusable CUDA context. Do not
            # pretend eager fallback is safe if synchronization itself fails.
            try:
                self.close()
                torch.cuda.synchronize(self.device)
            except RuntimeError as recovery:
                saved.clear()
                raise RuntimeError('CUDA Graph capture could not recover; disable CUDA Graphs and restart SpaghUI.') from recovery
            log.info('Ideogram 4.6 · CUDA Graph · fallback: %s', str(exc).splitlines()[0][:240])
            return
        finally:
            for cache, (k, v) in zip(self.caches, saved):
                cache.k[..., length-1:length, :].copy_(k)
                cache.v[..., length-1:length, :].copy_(v)
        log.info('Ideogram 4.6 · CUDA Graph · captured and logits checked · %s · %.2fs · KV capacity %d', backend, perf_counter()-started, capacity)

    def replay(self, ids, pos, rotary):
        if self.graph is None:
            raise RuntimeError('CUDA Graph is not prepared.')
        # Outside capture: cancellation and RAM checks, before every token.
        self.manager.check()
        length = self.caches[0].length
        if length >= self.caches[0].capacity or any(c.length != length for c in self.caches):
            raise ValueError('CUDA Graph KV cache capacity exceeded or inconsistent.')
        static_ids, static_pos, static_rope = self.inputs
        static_ids.copy_(ids)
        static_pos.copy_(pos)
        for dst, src in zip(static_rope, rotary):
            dst.copy_(src)
        self.index.fill_(length)
        self.graph.replay()
        for c in self.caches:
            c.length = length + 1
        self.replays += 1
        return self.output
