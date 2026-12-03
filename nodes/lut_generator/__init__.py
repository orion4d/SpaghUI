from pathlib import Path

import numpy as np
from PIL import Image

import metanode_lut as lut_io
from media_files import component, get_output_directory, subfolder
from utility_fields import choice, flag, number, slot, text, utility


def generate(before, after, test, size, count, scale, method, smoothing, anchoring, save, format, folder, name):
    lut = lut_io.estimate(before, after, size, count, scale, method, smoothing, anchoring)
    path = ""
    if save:
        root = Path(get_output_directory())
        directory = root / subfolder(folder)
        directory.mkdir(parents=True, exist_ok=True)
        name = component(name)
        destination = directory / f"{name}.{format}"
        number = 2
        while destination.exists():
            destination = directory / f"{name}_{number}.{format}"
            number += 1
        lut_io.write(destination, lut, format)
        path = destination.relative_to(root).as_posix()
    x, y = np.meshgrid(np.linspace(0, 255, 256), np.linspace(0, 255, 256))
    chart = Image.fromarray(np.rint(np.stack((x, y, (x + y) / 2), axis=-1)).astype(np.uint8))
    return lut_io.apply(chart, lut), lut_io.apply(test or before, lut), path, lut


NODE = utility("Générer une LUT 3D", None, generate, (
    slot("before", "Image avant", "image"), slot("after", "Image après", "image"),
    slot("test", "Image de test", "image", optional=True),
    number("size", "Taille", 17, minimum=9, maximum=65, step=1),
    number("samples", "Échantillons", 5000, minimum=16, maximum=50000, step=1),
    number("scale", "Échelle d’analyse", .5, minimum=.1, maximum=1, step=.1),
    choice("method", "Interpolation", "linear", (("linear", "Linéaire"), ("nearest", "Plus proche"),
                                                ("cubic", "Voisins pondérés"))),
    number("smoothing", "Lissage", .1, minimum=0, maximum=1, step=.05),
    number("anchoring", "Ancrage neutre", .15, minimum=0, maximum=1, step=.05),
    flag("save", "Enregistrer", True),
    choice("format", "Format", "cube", (("cube", "CUBE"), ("3dl", "3DL"), ("csp", "CSP"))),
    text("folder", "Sous-dossier", "LUT", maximum=240), text("name", "Nom", "lut", maximum=95),
), (("out", "Aperçu", "image"), ("out_test", "Image de test", "image"), ("out_path", "Fichier LUT", "text"),
    ("out_lut", "LUT 3D", "lut")), category="LUT", icon="▦", editor="lut-generator", volatile=True, run_target=True,
    description="Estime une LUT à partir d’images avant et après. La sortie LUT fonctionne aussi sans enregistrement.")
