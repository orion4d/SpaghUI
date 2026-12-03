from utility_fields import choice, number, utility


def process(mode, gray, red, green, blue, alpha):
    if mode == "grayscale":
        return {"kind": mode, "values": [gray / 255]}
    values = [red / 255, green / 255, blue / 255]
    if mode == "rgba":
        values.append(alpha / 100)
    return {"kind": mode, "values": values}


NODE = utility("Composer une couleur", "Couleurs", process,
               (choice("mode", "Mode", "rgb", [("grayscale", "Gris"), ("rgb", "RVB"), ("rgba", "RVBA")]),
                number("gray", "Gris", minimum=0, maximum=255), number("red", "Rouge", minimum=0, maximum=255),
                number("green", "Vert", minimum=0, maximum=255), number("blue", "Bleu", minimum=0, maximum=255),
                number("alpha", "Alpha (%)", 100, minimum=0, maximum=100)),
               (("out", "Couleur", "color"),), icon="◉")
