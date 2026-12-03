from raster import image_from, pixels, size_ok
from utility_fields import choice, flag, number, slot, utility


MODES = [
    ("optimized_dubois_red_cyan", "Rouge/cyan · Dubois"),
    ("color_red_cyan", "Rouge/cyan · couleur"),
    ("half_color_red_cyan", "Rouge/cyan · demi-couleur"),
    ("gray_red_cyan", "Rouge/cyan · gris"),
    ("color_red_blue", "Rouge/bleu · couleur"),
    ("half_color_red_blue", "Rouge/bleu · demi-couleur"),
    ("gray_red_blue", "Rouge/bleu · gris"),
]


def process(image, depth, *settings):
    size_ok(image.width * 2, image.height)
    import torch

    from .implementation import Orion4D_DepthAnaglyph

    source = torch.from_numpy(pixels(image, "RGB")).unsqueeze(0)
    depth_mode = "L" if depth.mode == "L" else "RGB"
    depth_values = pixels(depth, depth_mode)
    if depth_mode == "L":
        depth_values = depth_values[..., None]
    depth_tensor = torch.from_numpy(depth_values).unsqueeze(0)
    with torch.inference_mode():
        results = Orion4D_DepthAnaglyph().generate(source, depth_tensor, *settings)
    anaglyph, sbs, left, right, depth = (image_from(result[0].numpy()) for result in results)
    return anaglyph, sbs, left, right, depth.convert("L")


NODE = utility(
    "Anaglyphe 3D Orion4D", "Stéréoscopie", process,
    (slot("image", "Image", "image"), slot("depth_map", "Carte de profondeur", "image"),
     number("strength", "Parallaxe (px)", 24, minimum=-256, maximum=256, step=.5),
     number("convergence", "Convergence", .5, minimum=0, maximum=1, step=.01),
     choice("shift_mode", "Décalage", "symmetric", [("symmetric", "Symétrique"), ("left_static", "Vue gauche fixe"),
                                                    ("right_static", "Vue droite fixe")]),
     flag("depth_invert", "Inverser la profondeur"),
     number("depth_blur", "Flou de profondeur (px)", 3, minimum=0, maximum=101, step=1),
     number("depth_gamma", "Gamma de profondeur", 1, minimum=.1, maximum=5, step=.05),
     number("depth_contrast", "Contraste de profondeur", 1, minimum=.1, maximum=5, step=.05),
     number("near_clip", "Seuil proche", 0, minimum=0, maximum=1, step=.01),
     number("far_clip", "Seuil lointain", 1, minimum=0, maximum=1, step=.01),
     choice("anaglyph_mode", "Anaglyphe", MODES[0][0], MODES),
     choice("sbs_layout", "Ordre côte à côte", "left_right",
            [("left_right", "Gauche puis droite"), ("right_left", "Droite puis gauche")]),
     flag("swap_eyes", "Inverser les yeux"),
     choice("padding_mode", "Bords", "border", [("border", "Étendre"), ("reflection", "Réfléchir"), ("zeros", "Noir")]),
     choice("interpolation", "Interpolation", "bilinear",
            [("bilinear", "Bilinéaire"), ("bicubic", "Bicubique"), ("nearest", "Plus proche voisin")])),
    (("out", "Anaglyphe", "image"), ("out_sbs", "Côte à côte", "image"), ("out_left", "Vue gauche", "image"),
     ("out_right", "Vue droite", "image"), ("out_depth", "Profondeur traitée", "image")),
    category="Composition", editor="anaglyph-presets", icon="▦",
    description="Génère cinq rendus stéréoscopiques à partir d’une image et d’une carte de profondeur.",
)
