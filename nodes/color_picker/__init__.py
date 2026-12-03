import re

from utility_fields import text, utility


HEX_COLOR = re.compile(r"#[0-9a-fA-F]{6}")


def process(value):
    if not HEX_COLOR.fullmatch(value):
        raise ValueError("Enter a color in #RRGGBB format.")
    red, green, blue = (int(value[index:index + 2], 16) for index in (1, 3, 5))
    color = {"kind": "rgb", "values": [red / 255, green / 255, blue / 255]}
    return color, value.upper(), red, green, blue


NODE = utility(
    "Roue chromatique", "Couleurs", process, (text("hex", "Hexa", "#FF0000", socket=False, maximum=7),),
    (("out", "Couleur RVB", "color"), ("out_hex", "Hexa", "text"),
     ("out_r", "Rouge", "number"), ("out_g", "Vert", "number"), ("out_b", "Bleu", "number")),
    icon="◉", editor="color-picker",
    description="Choisis une couleur sur la roue, saisis son code hexa ou prélève-la à la pipette sur une image du graphe.",
)
