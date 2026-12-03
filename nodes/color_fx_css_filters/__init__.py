from metanode_color import effect
from utility_fields import number


NODE = effect('css_filters', 'Filtres CSS FX', (
    number('blur', 'Flou', 0.0, minimum=0.0, maximum=20.0, step=0.1),
    number('brightness', 'Luminosité', 100.0, minimum=0.0, maximum=300.0, step=1.0),
    number('contrast', 'Contraste', 100.0, minimum=0.0, maximum=300.0, step=1.0),
    number('saturate', 'Saturation', 100.0, minimum=0.0, maximum=300.0, step=1.0),
    number('grayscale', 'Niveaux de gris', 0.0, minimum=0.0, maximum=100.0, step=1.0),
    number('sepia', 'Sépia', 0.0, minimum=0.0, maximum=100.0, step=1.0),
    number('hue_rotate', 'Rotation de teinte', 0.0, minimum=-180.0, maximum=180.0, step=1.0),
    number('invert', 'Inversion', 0.0, minimum=0.0, maximum=100.0, step=1.0),
))
