from utility_fields import text, utility
from utility_text import substitute


def process(pattern, *values):
    return substitute(pattern, {str(index): value for index, value in enumerate(values, 1) if value is not None})


NODE = utility("Modèle de texte", "Texte", process,
               (text("pattern", "Modèle", socket=False),
                *(text(f"value_{index}", "{" + str(index) + "}", None) for index in range(1, 10))),
               (("out", "Texte", "text"),), icon="T",
               description="Insère les valeurs {1} à {9}. Double les accolades pour les afficher.")
