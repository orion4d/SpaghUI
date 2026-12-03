from utility_fields import flag, slot, utility


def process(condition, when_true, when_false):
    return when_true() if condition else when_false()


NODE = utility("Condition", "Valeurs", process,
               (flag("condition", "Condition", True), slot("true", "Si vrai", lazy=True),
                slot("false", "Si faux", lazy=True)), (("out", "Valeur", "any"),), icon="⇄")
