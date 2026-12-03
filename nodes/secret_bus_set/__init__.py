from utility_fields import text, utility


def process(name, value):
    return value


NODE = utility("Émettre une variable texte", "Texte", process,
               (text("name", "Nom du bus", "message", socket=False, maximum=80),
                text("value", "Texte", multiline=True)),
               (("out", "Texte", "text"),), category="Secret Agent")
