from metanode_color import apply_effects
from utility_fields import slot, utility


def process(image, *effects):
    active = [effect for effect in effects if effect and effect["enabled"]]
    log = "\n".join(f"{index}. {effect['label']}" for index, effect in enumerate(active, 1))
    return apply_effects(image, active), log or "No active effects."


NODE = utility("Récepteur Color Pro", None, process, (
    slot("image", "Image", "image"),
    *(slot(f"fx_{i}", f"Effet {i}", "color_fx", optional=True) for i in range(1, 17)),
), (("out", "Image", "image"), ("out_log", "Journal", "text")), category="ColorGrading",
    editor="color-pro", description="Applique les effets couleur dans l’ordre des entrées.")
