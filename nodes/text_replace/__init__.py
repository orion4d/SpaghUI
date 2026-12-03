from utility_fields import choice, text, utility
from utility_text import MAX_TEXT


def process(value, old, new, mode):
    count = value.count(old)
    if mode == "first":
        count = min(count, 1)
    if len(value) + count * (len(new) - len(old)) > MAX_TEXT:
        raise ValueError("The replacement text exceeds the size limit.")
    return value.replace(old, new, count)


NODE = utility("Remplacer du texte", "Texte", process,
               (text("text", "Texte"), text("old", "Rechercher"), text("new", "Remplacer par"),
                choice("mode", "Occurrences", "all", [("all", "Toutes"), ("first", "Première")])),
               (("out", "Texte", "text"),), icon="T")
