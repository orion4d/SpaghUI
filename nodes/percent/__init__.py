from utility_fields import number, utility


def process(value):
    return value


NODE = utility("Pourcentage", "Valeurs", process,
               (number("value", "Pourcentage (%)", 100, minimum=0, maximum=100),), icon="%")
