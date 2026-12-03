from raster import color as components
from utility_fields import color, utility


def process(value):
    result = list(map(float, components(value)))
    return {"kind": {1: "grayscale", 3: "rgb", 4: "rgba"}[len(result)], "values": result}


NODE = utility("Couleur", "Couleurs", process, (color(),), (("out", "Couleur", "color"),), icon="◉")
