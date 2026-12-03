from utility_fields import slot, text, utility


def process(name, value):
    return value


NODE = utility("Lire une variable texte", "Texte", process,
               (text("name", "Nom du bus", "message", socket=False, maximum=80),
                slot("value", "Émetteur du même nom", "text")),
               (("out", "Texte", "text"),), category="Secret Agent", hidden_ports=frozenset({"value"}))
