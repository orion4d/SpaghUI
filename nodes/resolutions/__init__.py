from utility_fields import choice, number, utility


PRESETS = {
    "hd": ("HD 1080p", 1920, 1080), "hd720": ("HD 720p", 1280, 720),
    "ntsc_mpeg": ("NTSC MPEG-2", 704, 480), "ntsc": ("NTSC", 720, 486),
    "ntsc_dv": ("NTSC DV", 720, 480), "pal": ("PAL", 720, 576), "pal_mpeg": ("PAL MPEG-2", 702, 576),
    "uhd": ("UHD 4K", 3840, 2160), "uhd2": ("UHD 8K", 7680, 4320),
    "dci2_flat": ("DCI 2K Flat", 1998, 1080), "dci2_scope": ("DCI 2K Scope", 2048, 858),
    "dci2_full": ("DCI 2K Full", 2048, 1080), "dci4_flat": ("DCI 4K Flat", 3996, 2160),
    "dci4_scope": ("DCI 4K Scope", 4096, 1716), "dci4_full": ("DCI 4K Full", 4096, 2160),
    **{f"square_{size}": ("Carré", size, size) for size in (256, 512, 1024, 2048, 4096, 8192)},
}


def process(preset, width, height):
    return (width, height) if preset == "custom" else PRESETS[preset][1:]


NODE = utility("Résolutions", "Valeurs", process,
               (choice("preset", "Format", "hd", [
                   *((key, f"{label} · {width} × {height}") for key, (label, width, height) in PRESETS.items()),
                   ("custom", "Personnalisé"),
               ]), number("width", "Largeur (px)", 1920, minimum=1, step=1),
                number("height", "Hauteur (px)", 1080, minimum=1, step=1)),
               (("out_width", "Largeur", "number"), ("out_height", "Hauteur", "number")), icon="▭")
