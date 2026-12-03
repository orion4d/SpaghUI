from nodes import Node
from nodes.cluster import TYPES, identity
from utility_fields import choice, text


NODE = Node("Cluster Output", "↦", "Utilities", identity, ports=(("value", "Value"),),
            outputs=(("out", "Valeur"),),
            fields={"name": text("name", "Port name", "Output", socket=False, maximum=80).field,
                    "kind": choice("kind", "Type", "any", TYPES).field},
            editor="cluster-output", group="Graphe", collects=True,
            preserve_mode=True, preserve_color_model=True)
