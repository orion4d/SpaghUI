from graph_values import InactiveOutput
from utility_fields import flag, slot, utility


def gate(opened, value):
    if not opened:
        return InactiveOutput("The execution gate is closed.")
    return value()


NODE = utility("Porte d’exécution", None, gate, (flag("continue", "Laisser passer", True),
               slot("input", "Entrée", lazy=True)), (("out", "Sortie", "any"),), category="Routing",
               icon="⇥", description="Laisse passer la valeur ou suspend la branche en aval.")
