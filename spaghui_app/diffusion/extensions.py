"""Optional diffusion backends registered by autonomous node packs.

A backend owns checkpoint detection and component operations; shared graph values,
KSampler controls and memory budgets stay in the application.
"""
_BACKENDS = {}


def register(name, backend):
    _BACKENDS[name] = backend


def get_backend(family):
    return _BACKENDS.get(family)


def detect_family(checkpoint, keys, kind):
    for family, backend in _BACKENDS.items():
        if backend.matches(checkpoint, keys, kind):
            return family
    return None
