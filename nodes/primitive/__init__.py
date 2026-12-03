from local_nodes import _argument
from nodes import Node
from nodes.color import process as color_value
from utility_fields import choice, color, flag, number, text


FIELDS = {
    item.key: item.field
    for item in (
        choice("mode", "Type", "auto", (
            ("auto", "Automatique"), ("number", "Décimal"), ("integer", "Entier"),
            ("text", "Texte"), ("boolean", "Booléen"), ("color", "Couleur"),
        )),
        number("number", "Valeur"),
        number("integer", "Valeur", step=1),
        text("text", "Valeur", multiline=True),
        flag("boolean", "Valeur"),
        color("color", "Valeur"),
    )
}


def process(params):
    mode = _argument(FIELDS["mode"], params.get("mode", "auto"))
    if mode == "auto":
        raise ValueError("Connect the node to a compatible input or choose a value type.")
    spec = FIELDS[mode]
    value = _argument(spec, params.get(mode, spec["default"]))
    return {"out": color_value(value) if mode == "color" else value}


NODE = Node(
    "Primitive", "◆", "Utilitaires", process, ports=(), fields=FIELDS, editor="primitive",
    outputs=(("out", "Valeur"),), output_types={"out": "any"}, group="Valeurs", control_provider=True,
    description="Fournit une valeur réglable. En mode automatique, le premier lien adopte le type et la valeur de l’entrée.",
)
