from utility_fields import number, utility


def process(value):
    return value


NODE = utility("Nombre", "Valeurs", process, (number("value", "Valeur"),), icon="#")
