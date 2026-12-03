from utility_fields import slot, utility


def process(value):
    return value


NODE = utility(
    "Afficher le texte", "Texte", process, (slot("text", "Texte", "text"),),
    (("out", "Texte", "text"),), icon="T", editor="display", collects=True, run_target=True,
    description="Affiche le texte ou la série dans le nœud et transmet la valeur à sa sortie.",
)
