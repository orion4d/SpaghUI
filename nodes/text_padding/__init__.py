from utility_fields import choice, number, text, utility


def process(value, width, padding, alignment):
    if len(padding) != 1:
        raise ValueError("Enter one padding character.")
    if alignment == "start":
        return value.rjust(width, padding)
    if alignment == "end":
        return value.ljust(width, padding)
    return value.center(width, padding)


NODE = utility("Compléter du texte", "Texte", process,
               (text("text", "Texte"), number("width", "Longueur", minimum=0, maximum=65536, step=1),
                text("padding", "Caractère", " ", maximum=1),
                choice("alignment", "Remplir", "start", [("start", "Au début"), ("end", "À la fin"), ("center", "Des deux côtés")])),
               (("out", "Texte", "text"),), icon="T")
