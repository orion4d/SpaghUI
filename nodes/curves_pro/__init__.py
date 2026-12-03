import json

from graph_values import DeferredOutput
from metanode_color import DEFAULT_CURVES, apply_effects, calc_histogram_pil, descriptor, normalized_curves
from utility_fields import flag, slot, text, utility


def process(image, enabled, label, raw):
    curves = json.dumps(normalized_curves(raw))
    fx = descriptor("curves", enabled, label or "Curves Pro", {"all_curves_json": curves})

    def histogram():
        if image is None:
            return "{}"
        rgb = image.convert("RGB")
        return json.dumps({key: calc_histogram_pil(rgb, channel) for key, channel in
                           (("rgb", "RGB"), ("r", "Red"), ("g", "Green"), ("b", "Blue"))})

    return fx, apply_effects(image, [fx]), curves, DeferredOutput(histogram)


NODE = utility("Courbes Pro", None, process, (
    slot("image", "Image", "image", optional=True), flag("enabled", "Appliquer", True),
    text("label", "Libellé", "Curves Pro", maximum=100),
    text("all_curves_json", "Courbes JSON", json.dumps(DEFAULT_CURVES), multiline=True, accepts_number=False),
), (("out", "Effet couleur", "color_fx"), ("out_image", "Image", "image"),
    ("all_curves_json", "Courbes JSON", "text"), ("out_histogram", "Histogramme JSON", "text")),
    category="ColorGrading", editor="curves-pro", volatile=True,
    description="Édite quatre courbes et affiche l’histogramme de l’image reliée.")
