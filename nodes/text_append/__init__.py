from utility_fields import text, utility
from utility_text import limited


def process(separator, *values):
    present = [value for value in values if value is not None]
    return limited(part for index, value in enumerate(present)
                   for part in ((separator, value) if index else (value,)))


NODE = utility("Concaténer du texte", "Texte", process,
               (text("separator", "Séparateur"), text("a", "Texte A"), text("b", "Texte B"),
                *(text(letter.lower(), f"Texte {letter}", None) for letter in "CDEFGHIJ")),
               (("out", "Texte", "text"),), icon="T")
