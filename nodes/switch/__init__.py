from string import ascii_uppercase

from utility_fields import choice, slot, utility


KEYS = ascii_uppercase[:10]


def process(selected, *inputs):
    value = inputs[KEYS.index(selected)]()
    if value is None:
        raise ValueError(f"Connect input {selected}.")
    return value


NODE = utility("Commutateur", "Valeurs", process,
               (choice("selected", "Entrée active", "A", ((key, key) for key in KEYS)),
                *(slot(key.lower(), f"Valeur {key}", optional=True, lazy=True) for key in KEYS)),
               (("out", "Valeur", "any"),), icon="⇄")
