"""Cache keys and memory accounting for graph outputs. The caller owns the cache and run lock."""
import hashlib
import json

from PIL import Image

from color_models import CMYK_ALPHA
from graph_values import Lut3D, Series
from sound_values import Audio


def parameter_signature(indexed):
    return hashlib.sha256(json.dumps([
        (node_id, node["type"], node.get("params", {}), node.get("inputs", {}))
        for node_id, node in indexed.items()
    ], sort_keys=True).encode()).hexdigest()


def output_key(kind, params, inputs, identity, execution_number, *, context, dynamic_scope, signature):
    # Lazy inputs may still be unresolved. Dynamic nodes need distinct keys even within one run.
    key_data = (kind, params, [(port, item[0]) for port, item in inputs.items()], identity,
                execution_number, context, dynamic_scope, signature)
    return hashlib.sha256(json.dumps(key_data, sort_keys=True).encode()).hexdigest()


def lookup(cache, key, *, read_only):
    entry = cache.get(key)
    if entry is None:
        return None
    if not read_only:
        cache.move_to_end(key)
    return entry[0]


def _size(value):
    if isinstance(value, Image.Image):
        return value.width * value.height * (len(value.getbands()) + (CMYK_ALPHA in value.info))
    if isinstance(value, Audio):
        return value.samples.nbytes
    if isinstance(value, Lut3D):
        return value.table.nbytes
    if isinstance(value, str):
        return len(value) * 4
    return 512


def store(cache, key, outputs, *, used, limit):
    """Insert a cache miss and return the new byte count. Never retain lazy sequences."""
    if any(isinstance(value, Series) for value in outputs.values()):
        return used
    size = sum(_size(value) for value in outputs.values())
    if size > limit:
        return used
    while used + size > limit:
        _, (_, evicted) = cache.popitem(last=False)
        used -= evicted
    cache[key] = outputs, size
    return used + size
