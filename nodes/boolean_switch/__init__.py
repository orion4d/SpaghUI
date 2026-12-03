from graph_values import DeferredOutput, InactiveOutput
from utility_fields import flag, slot, utility


def switch(toggle, a, b):
    def selected():
        value = b() if toggle else a()
        return value if value is not None else InactiveOutput("The selected branch is unconnected.")

    return toggle, DeferredOutput(selected)


NODE = utility("Boolean Switch", None, switch, (flag("toggle", "Sélectionner B"),
               slot("road_a", "A", optional=True, lazy=True), slot("road_b", "B", optional=True, lazy=True)),
               (("out", "Booléen", "boolean"), ("out_value", "Valeur sélectionnée", "any")), category="Routing",
               icon="⇄", description="Sélectionne A ou B et transmet l’état du sélecteur.")
