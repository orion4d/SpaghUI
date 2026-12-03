from pathlib import Path

import metanode_lut as lut_io
from media_files import MAX_UPLOAD, read_file
from utility_fields import choice, control, number, slot, utility


def process(image, lut, file, intensity, opacity, data_order, table_order):
    used_file = ""
    if lut is None and file:
        path = Path(read_file(file))
        if path.suffix.lower() != ".cube":
            raise ValueError("Select a .cube LUT.")
        stat = path.stat()
        if stat.st_size > MAX_UPLOAD:
            raise ValueError("LUT file size is limited to 32 MB.")
        lut = lut_io.read_cube(path, (stat.st_mtime_ns, stat.st_size))
        used_file = file
    if lut is None:
        return image, ""
    return lut_io.apply(image, lut, intensity, opacity, data_order, table_order), used_file


ORDERS = (("RGB", "RVB"), ("BGR", "BVR"))
NODE = utility("Appliquer une LUT 3D", None, process, (
    slot("image", "Image", "image"), slot("lut", "LUT 3D", "lut", optional=True),
    control("file", "Fichier .cube", "file", "", accepts=("text",), accept=".cube"),
    number("intensity", "Intensité", 1, minimum=0, maximum=2, step=.05),
    number("opacity", "Opacité", 1, minimum=0, maximum=1, step=.05),
    choice("data_order", "Ordre de l’image", "RGB", ORDERS),
    choice("table_order", "Ordre de la table", "RGB", ORDERS),
), (("out", "Image", "image"), ("out_path", "Fichier LUT", "text")), category="LUT", icon="▦", volatile=True,
    description="Applique une LUT du graphe ou importée en .cube, avec intensité et opacité réglables.")
