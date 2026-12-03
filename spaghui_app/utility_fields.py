"""Controls and typed sockets used by the utility node packages."""

from dataclasses import dataclass

from local_nodes import _argument
from nodes import Node


@dataclass(frozen=True)
class Input:
    key: str
    label: str
    kind: str
    field: dict | None = None
    socket: bool = True
    optional: bool = False
    lazy: bool = False
    accepts: tuple[str, ...] = ()


def control(key, label, kind, default, *, socket=True, lazy=False, accepts=(), **settings):
    field = {"kind": kind, "label": label, "default": default, "optional": default is None, **settings}
    return Input(key, label, kind, field, socket, optional=socket, lazy=lazy, accepts=accepts)


def number(key, label, default=0, *, minimum=None, maximum=None, step="any"):
    return control(key, label, "number", default, minimum=minimum, maximum=maximum, step=step)


def text(key, label, default="", *, multiline=False, socket=True, maximum=65536, accepts_number=True):
    accepted = ("text", "number") if socket and accepts_number else ()
    return control(key, label, "text", default, multiline=multiline, socket=socket,
                   maximumLength=maximum, accepts=accepted)


def flag(key, label, default=False, *, socket=True, lazy=False):
    return control(key, label, "boolean", default, socket=socket, lazy=lazy)


def choice(key, label, default, options):
    return control(key, label, "select", default, socket=False, options=list(options))


def slot(key, label, kind="any", *, optional=False, lazy=False, accepts=()):
    return Input(key, label, kind, optional=optional, lazy=lazy, accepts=accepts)


def color(key="color", label="Couleur"):
    return control(key, label, "color", {"kind": "rgb", "values": [0, 0, 0]})


def utility(name, group, operation, inputs=(), outputs=(("out", "Valeur", "number"),), *,
            icon="▦", editor=None, terminal=False, collects=False, uses_execution_number=False, description="",
            category="Utilitaires", run_target=False, volatile=False, hidden_ports=frozenset(), uses_checkpoint=False):
    sockets = [item for item in inputs if item.socket]

    def process(params, *linked, **context):
        values = dict(zip((item.key for item in sockets), linked, strict=True))
        def read(item):
            value = values.get(item.key)
            if item.field is None:
                return value

            def field_value(value):
                if value is None:
                    value = params.get(item.key, item.field["default"])
                elif item.kind == "text" and "number" in item.accepts and type(value) in (int, float):
                    value = number_text(value)
                return _argument(item.field, value)

            return (lambda: field_value(value())) if item.lazy else field_value(value)

        result = operation(*(read(item) for item in inputs), **context)
        if len(outputs) == 1:
            result = (result,)
        return dict(zip((key for key, _, _ in outputs), result if outputs else (), strict=True))

    return Node(name, icon, category, process, ports=tuple((item.key, item.label) for item in sockets),
                fields={item.key: item.field for item in inputs if item.field is not None},
                terminal=terminal, editor=editor, outputs=tuple((key, label) for key, label, _ in outputs),
                port_types={item.key: item.kind for item in sockets},
                output_types={key: kind for key, _, kind in outputs},
                accepted_port_types={item.key: item.accepts for item in sockets if item.accepts},
                optional_ports=frozenset(item.key for item in sockets if item.optional),
                lazy_ports=frozenset(item.key for item in sockets if item.lazy),
                collects=collects, uses_execution_number=uses_execution_number, preserve_mode=True,
                group=group, description=description, run_target=run_target, volatile=volatile,
                hidden_ports=hidden_ports, uses_checkpoint=uses_checkpoint,
                control_provider=(not terminal and not run_target and not uses_checkpoint and
                    all(item.kind in {"number", "text", "boolean", "color", "color_fx", "select"} for item in inputs) and
                    all(kind in {"number", "text", "boolean", "color", "color_fx"} for _, _, kind in outputs)))


def number_text(value):
    return str(value) if isinstance(value, int) else format(value, ".15g")
