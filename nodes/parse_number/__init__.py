from utility_fields import number, text, utility


def process(value, base):
    try:
        return int(value, base)
    except ValueError as exc:
        raise ValueError(f"The text does not contain a base-{base} integer.") from exc


NODE = utility("Convertir en nombre", "Valeurs", process,
               (text("text", "Texte", "0"), number("base", "Base", 10, minimum=2, maximum=36, step=1)),
               icon="#")
