"""Contract and discovery for the local node packages."""

from dataclasses import asdict, dataclass, field
from importlib import import_module
import json
from pathlib import Path
import re
from typing import Any, Callable

from PIL import Image


_LABELS = json.loads(Path(__file__).with_name("english_labels.json").read_text(encoding="utf-8"))
_NUMBERED_LABEL = re.compile(r"(Effet|Masque TIFF|Sortie|Sous-dossier|Valeur|Texte) (\w+)")


def english_label(label):
    if label in _LABELS:
        return _LABELS[label]
    if label.startswith("Carré · "):
        return "Square" + label[len("Carré"):]
    if match := _NUMBERED_LABEL.fullmatch(label):
        name, suffix = match.groups()
        return f"{_LABELS.get(name, {'Effet': 'Effect', 'Masque TIFF': 'TIFF mask'}.get(name, name))} {suffix}"
    return label


def describe_field(spec):
    field = {"kind": "number", **asdict(spec)} if isinstance(spec, NumberField) else dict(spec)
    field["label"] = english_label(field["label"])
    if "options" in field:
        field["options"] = [(value, english_label(label)) for value, label in field["options"]]
    return field


@dataclass(frozen=True)
class NumberField:
    label: str
    default: int | float
    minimum: int | float
    maximum: int | float
    step: int | float = 1


@dataclass(frozen=True)
class ModelFiles:
    name: str
    label: str
    extensions: tuple[str, ...]
    settings_key: str
    clear_cache: Callable[[], None]


@dataclass(frozen=True)
class Node:
    name: str
    icon: str
    category: str
    process: Callable[..., Image.Image | dict[str, Any]]
    ports: tuple[tuple[str, str], ...] = (("image", "Image"),)
    fields: dict[str, NumberField | dict[str, Any]] = field(default_factory=dict)
    terminal: bool = False
    editor: str | None = None
    models: ModelFiles | None = None
    outputs: tuple[tuple[str, str], ...] = (("out", "Image"),)
    port_types: dict[str, str] = field(default_factory=dict)
    output_types: dict[str, str] = field(default_factory=dict)
    accepted_port_types: dict[str, tuple[str, ...]] = field(default_factory=dict)
    optional_ports: frozenset[str] = frozenset()
    preserve_mode: bool = False
    description: str = ""
    group: str | None = None
    lazy_ports: frozenset[str] = frozenset()
    collects: bool = False
    uses_execution_number: bool = False
    run_target: bool = False
    volatile: bool | Callable[[dict[str, Any]], bool] = False
    hidden_ports: frozenset[str] = frozenset()
    reads_parameters: bool = False
    preserve_color_model: bool = False
    uses_checkpoint: bool = False
    control_provider: bool = False
    preview_provider: bool = False
    uses_node_context: bool = False
    dynamic_port_pattern: str | None = None
    prepare_queue: Callable[[dict[str, Any]], dict[str, Any]] | None = None
    compact_dynamic_ports: bool = False

    def number(self, params, key):
        spec = self.fields[key]
        value = params.get(key, spec.default)
        if type(value) not in (float, int) or not spec.minimum <= value <= spec.maximum:
            raise ValueError(f"{english_label(spec.label)} must be between {spec.minimum} and {spec.maximum}.")
        return value

    def describe(self):
        return {
            "name": english_label(self.name), "icon": self.icon, "category": english_label(self.category),
            "description": english_label(self.description), "group": english_label(self.group) if self.group else None,
            "ports": [(key, english_label(label)) for key, label in self.ports if key not in self.hidden_ports],
            "terminal": self.terminal, "editor": self.editor, "runTarget": self.run_target,
            "outputs": () if self.terminal else tuple((key, english_label(label)) for key, label in self.outputs),
            "portTypes": {key: self.port_types.get(key, "image") for key, _ in self.ports},
            "outputTypes": {key: self.output_types.get(key, "image") for key, _ in self.outputs},
            "acceptedPortTypes": self.accepted_port_types,
            "optionalPorts": sorted(self.optional_ports),
            "fields": {key: describe_field(spec) for key, spec in self.fields.items()},
            "dynamicPortPattern": self.dynamic_port_pattern,
            "compactDynamicPorts": self.compact_dynamic_ports,
            "models": {"name": self.models.name, "label": english_label(self.models.label),
                       "extensions": self.models.extensions} if self.models else None,
        }


# Filled by discovery so a package may export multiple independent graph nodes.
NODE_PACKAGES = {}


def discover():
    catalog = {}
    NODE_PACKAGES.clear()
    for folder in sorted(Path(__file__).resolve().parent.iterdir()):
        if not folder.name.isidentifier() or not (folder / "__init__.py").is_file():
            continue
        package = import_module(f"{__name__}.{folder.name}")
        if hasattr(package, "NODES"):
            definitions = package.NODES
            if not isinstance(definitions, dict):
                raise ValueError(f"nodes/{folder.name} must export a NODES mapping.")
        else:
            node = getattr(package, "NODE", False)
            if node is None:
                continue
            definitions = {folder.name: node}
        for kind, node in definitions.items():
            if not isinstance(kind, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", kind):
                raise ValueError(f"Invalid node identifier in nodes/{folder.name}.")
            if not isinstance(node, Node):
                raise ValueError(f"nodes/{folder.name} must export NODE or NODES definitions.")
            if kind in catalog:
                raise ValueError(f"Duplicate node identifier: {kind}.")
            catalog[kind] = node
            NODE_PACKAGES[kind] = package
    return catalog
