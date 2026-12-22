"""Layer residency and CPU backing for quantized diffusion components."""

from collections import OrderedDict
from dataclasses import dataclass
from time import monotonic

import torch
from torch import nn

from studio_log import log


MIB = 2 ** 20


@dataclass
class TensorSlot:
    module: nn.Module
    name: str
    parameter: bool
    cpu: torch.Tensor

    def assign(self, value):
        collection = self.module._parameters if self.parameter else self.module._buffers
        collection[self.name] = value


class Unit:
    def __init__(self, name, modules):
        self.name = name
        self.slots = []
        self.active = 0
        self.loaded = False
        self.hooks = []
        unique = {}
        for module in modules:
            for parameter, tensors in ((True, module._parameters), (False, module._buffers)):
                for key, value in tensors.items():
                    if value is None:
                        continue
                    if value.is_meta or value.device.type != "cpu":
                        raise ValueError(f"Dynamic VRAM needs CPU-backed weights for {name}.{key}.")
                    self.slots.append(TensorSlot(module, key, parameter, value))
                    unique[id(value)] = value
        self.size = sum(value.numel() * value.element_size() for value in unique.values())

    def load(self, device):
        copies = {}
        # Publish the new tensors together so a failed allocation leaves the CPU model usable.
        try:
            for slot in self.slots:
                key = id(slot.cpu)
                if key not in copies:
                    value = slot.cpu.to(device=device)
                    if slot.parameter:
                        value = nn.Parameter(value, requires_grad=False)
                    copies[key] = value
        except BaseException:
            copies.clear()
            value = None
            raise
        for slot in self.slots:
            slot.assign(copies[id(slot.cpu)])
        self.loaded = True

    def offload(self):
        for slot in self.slots:
            slot.assign(slot.cpu)
        self.loaded = False


def layer_roots(model):
    roots = []
    for child in model.children():
        if isinstance(child, nn.ModuleList):
            for layer in child:
                if type(layer).forward is not nn.Module.forward:
                    roots.append(layer)
                else:
                    roots.extend(layer_roots(layer))
        else:
            roots.extend(layer_roots(child))
    return roots


class DynamicVRAM:
    def __init__(self, device, available):
        self.device = device
        self.available = available
        self.models = {}
        self.cache = OrderedDict()
        self.preferred = set()
        self.current = None
        self.check = lambda: None
        self.last_pressure_check = 0
        self._cache_limit = None
        self.release_idle = None

    def add(self, name, model):
        self.remove(name)
        groups = []
        grouped = set()
        paths = {id(module): key for key, module in model.named_modules()}
        for root in layer_roots(model):
            modules = list(root.modules())
            if any(id(module) in grouped for module in modules):
                continue
            unit = Unit(name + "." + paths[id(root)], modules)
            if not unit.size:
                continue
            grouped.update(id(module) for module in modules)
            unit.hooks.append(root.register_forward_pre_hook(
                lambda module, args, unit=unit: self.enter(unit)))
            unit.hooks.append(root.register_forward_hook(
                lambda module, args, output, unit=unit: self.leave(unit), always_call=True))
            groups.append(unit)
        base = Unit(name + ".shared", (module for module in model.modules() if id(module) not in grouped))
        self.models[name] = (base, groups)

    def remove(self, name):
        if self.current == name:
            self.end()
        entry = self.models.pop(name, None)
        if entry is None:
            return
        for unit in (entry[0], *entry[1]):
            for hook in unit.hooks:
                hook.remove()
            if unit.loaded:
                unit.offload()
            self.cache.pop(unit, None)
            self.preferred.discard(unit)

    def offload(self, name):
        entry = self.models.get(name)
        if entry is None:
            return 0
        released = 0
        for unit in (entry[0], *entry[1]):
            if unit.loaded and not unit.active:
                released += unit.size
                unit.offload()
                self.cache.pop(unit, None)
                self.preferred.discard(unit)
        return released

    def trim(self, needed):
        free = self.available()
        if needed <= free:
            return
        # A transfer backend can hold reusable storage outside the weight cache.
        if self.release_idle is not None:
            self.release_idle()
            free = self.available()
            if needed <= free:
                return
        ordered = sorted(self.cache, key=lambda unit: unit in self.preferred)
        for unit in ordered:
            if unit.active:
                continue
            unit.offload()
            self.cache.pop(unit, None)
            free = self.available()
            if needed <= free:
                return
        raise ValueError(
            f"Dynamic VRAM needs about {max(0, needed - free) / MIB:.0f} MiB more GPU memory "
            "for the active layer and image. Increase the VRAM budget or reduce the resolution."
        )

    def ensure(self, unit, reserve=0):
        if not unit.size or unit.loaded:
            return
        self.trim(unit.size + reserve)
        try:
            unit.load(self.device)
        except torch.cuda.OutOfMemoryError:
            # Drop inactive cached weights and retry once after clearing allocator fragmentation.
            for other in tuple(self.cache):
                if not other.active:
                    other.offload()
                    self.cache.pop(other, None)
            torch.cuda.empty_cache()
            self.trim(unit.size + reserve)
            unit.load(self.device)
        self.cache[unit] = None

    def activate(self, name, workspace, check):
        self.end()
        self.current = name
        self.check = check
        base, groups = self.models[name]
        base.active = 1
        self.preferred = {base}
        largest = max((unit.size for unit in groups), default=0)
        # Keep shared tensors and one complete layer executable alongside activation memory.
        # On a warm start the largest layer may already be resident.
        pending = sum(unit.size for unit in groups if not unit.loaded)
        slot = pending if pending + workspace + (0 if base.loaded else base.size) <= self.available() else largest
        self.trim(workspace + slot + (0 if base.loaded else base.size))
        self.ensure(base, workspace + slot)
        pending = sum(unit.size for unit in groups if not unit.loaded)
        if pending + workspace <= self.available():
            for unit in groups:
                check()
                self.ensure(unit, workspace)
                self.preferred.add(unit)
        else:
            # Limit cached *weights* between layers. Live activations already consume
            # part of workspace in available(), so demanding that much free memory
            # again on every entry would double-count them. Budget for the next
            # (possibly larger) transfer before allowing temporary weights to stay.
            self._cache_limit = sum(u.size for u in self.cache) + self.available() - workspace - largest
            for unit in groups:
                check()
                incoming = 0 if unit.loaded else unit.size
                if incoming + workspace + largest > self.available():
                    break
                self.ensure(unit, workspace + largest)
                self.preferred.add(unit)
        total = sum(unit.size for unit in (base, *groups))
        resident = sum(unit.size for unit in (base, *groups) if unit.loaded)
        log.info("Dynamic VRAM · %s · %.0f / %.0f MiB resident · %d layer(s)",
                 name, resident / MIB, total / MIB, len(groups))

    def enter(self, unit):
        self.check()
        unit.active += 1
        self.ensure(unit)
        now = monotonic()
        if now - self.last_pressure_check >= .2:
            self.trim(0)
            self.last_pressure_check = now
        if unit in self.cache:
            self.cache.move_to_end(unit)

    def leave(self, unit):
        unit.active = max(0, unit.active - 1)
        if (self._cache_limit is not None and not unit.active and unit.loaded
                and unit not in self.preferred and sum(u.size for u in self.cache) > self._cache_limit):
            # Only retire the completed layer. Another stream may have staged
            # its successor already, even though its forward has not started.
            unit.offload()
            self.cache.pop(unit, None)

    def end(self):
        self._cache_limit = None
        self.release_idle = None
        if self.current in self.models:
            base, groups = self.models[self.current]
            for unit in (base, *groups):
                unit.active = 0
        self.current = None
        self.check = lambda: None
