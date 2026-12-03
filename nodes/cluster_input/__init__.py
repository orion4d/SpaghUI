from nodes import Node
from nodes.cluster import TYPES, identity
from utility_fields import choice, text


NODE = Node("Cluster Input", "↦", "Utilities", identity, ports=(("value", "External input"),),
            hidden_ports=frozenset({"value"}), outputs=(("out", "Valeur"),),
            fields={"name": text("name", "Port name", "Input", socket=False, maximum=80).field,
                    "kind": choice("kind", "Type", "any", TYPES).field},
            editor="cluster-input", group="Graphe", collects=True,
            preserve_mode=True, preserve_color_model=True)
