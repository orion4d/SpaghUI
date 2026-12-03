from utility_fields import slot, utility


def process(value):
    return value


NODE = utility("Relais", "Valeurs", process, (slot("value", "Valeur"),),
               (("out", "Valeur", "any"),), icon="»")
