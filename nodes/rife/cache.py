"""Bounded RGB storage shared by RIFE results still in use by the graph."""
import gc
import math
import sys
from tempfile import TemporaryFile
from threading import Lock, local
from weakref import WeakSet, finalize

from PIL import Image
import psutil

from app_paths import PROJECT_ROOT
from media_files import ACTIVE, embedded_workflow
from studio_log import log


_MAX_RAM = 8 * 2**30
_RESERVE = 2 * 2**30
_stores = WeakSet()
_budget_lock = Lock()
_worker = local()


class _WorkerLifetime:
    """The workflow queue uses one worker until its last queued job finishes."""


class _JobBoundary:
    """Observe the worker leaving its export context, without parsing or changing messages."""
    def __init__(self):
        self.unregister = finalize(_worker.lifetime, log.removeFilter, self)
        self.unregister.atexit = False

    def __call__(self, record):
        # A logger-level filter runs before the handlers acquire their locks.
        if getattr(_worker, "job", None) is self and ACTIVE.get() is None:
            # A failed downstream node still owns its traceback during error reporting.
            # Wait for the next job's start or the worker's exit in that case.
            if sys.exception() is not None:
                return True
            _worker.job = None
            # Never remove a filter mid-iteration. Worker exit also handles muted logs.
            finalize(record, self.unregister).atexit = False
            _collect_unused()
        return True


def _collect_unused():
    # The graph evaluator's recursive closures can keep finished Series in cycles.
    # Collect only unreachable results. Live branches may still need any frame.
    if _stores:
        gc.collect()


def _begin_cache():
    # Run outside the budget lock. A new job can start on the same queue worker.
    _collect_unused()
    if not hasattr(_worker, "lifetime"):
        _worker.lifetime = _WorkerLifetime()
        finalize(_worker.lifetime, _collect_unused).atexit = False
    # Only a native scheduled workflow has an embedded workflow provider.
    # Plain exports and direct RIFE callers need no job-completion listener.
    if embedded_workflow() is not None and getattr(_worker, "job", None) is None:
        _worker.job = _JobBoundary()
        log.addFilter(_worker.job)


class _Frames:
    """Keep immutable RGB bytes in RAM, then append overflow to a temporary file."""
    def __init__(self, size):
        _begin_cache()
        self.size = size
        self.nbytes = math.prod(size) * 3
        self.offsets = []
        self._ram = []
        self._file = None
        self._lock = Lock()
        self.disk_bytes = 0
        with _budget_lock:
            _stores.add(self)

    @property
    def ram_bytes(self):
        return len(self._ram) * self.nbytes

    def _retain(self, data):
        with _budget_lock:
            used = sum(store.ram_bytes for store in _stores)
            # Available RAM already excludes our live frames. Count those only once.
            try:
                available = psutil.virtual_memory().available
            except (OSError, psutil.Error):
                return False
            limit = min(_MAX_RAM, (available + used - _RESERVE) // 4)
            if used + self.nbytes > limit:
                return False
            try:
                # Reuse immutable bytes but detach views of reusable transfer buffers.
                self._ram.append(bytes(data))
            except MemoryError:
                return False
            return True

    def put(self, image):
        if image is None:
            if not self.offsets:
                raise ValueError("RIFE cannot repeat an empty frame cache.")
            self.offsets.append(self.offsets[-1])
            return
        if isinstance(image, Image.Image):
            if image.mode != "RGB" or image.size != self.size:
                raise ValueError("Invalid RGB frame in RIFE cache.")
            data = image.tobytes()
        else:
            data = image if isinstance(image, bytes) else memoryview(image).cast("B")
        if len(data) != self.nbytes:
            raise ValueError("Invalid RGB frame length in RIFE cache.")
        if self._file is None and self._retain(data):
            self.offsets.append(self.ram_bytes - self.nbytes)
            return
        try:
            with self._lock:
                if self._file is None:
                    folder = PROJECT_ROOT / "tmp"
                    folder.mkdir(exist_ok=True)
                    self._file = TemporaryFile(dir=folder)
                    self._close_file = finalize(self, self._file.close)
                self._file.seek(self.disk_bytes)
                if self._file.write(data) != self.nbytes:
                    raise OSError("Incomplete RIFE cache write.")
                self.offsets.append(self.ram_bytes + self.disk_bytes)
                self.disk_bytes += self.nbytes
        except OSError as exc:
            raise ValueError(f"RIFE could not cache the frames. Check free space in {PROJECT_ROOT / 'tmp'}.") from exc

    def get(self, i):
        if not 0 <= i < len(self.offsets):
            raise IndexError(i)
        offset = self.offsets[i]
        if offset < self.ram_bytes:
            data = self._ram[offset // self.nbytes]
        else:
            with self._lock:
                self._file.seek(offset - self.ram_bytes)
                data = self._file.read(self.nbytes)
        return Image.frombytes("RGB", self.size, data)

    def close(self):
        self.offsets.clear()
        with _budget_lock:
            self._ram.clear()
        if self._file is not None:
            self._close_file()
