from metanode_color import effect
from utility_fields import flag, number, text


NODE = effect('photo_filter', 'Filtre photo FX', (
    text('color_hex', 'Couleur hexadécimale', '#EC8A3C', maximum=16),
    number('density', 'Densité', 25.0, minimum=0.0, maximum=100.0, step=1.0),
    flag('preserve_luminosity', 'Préserver la luminosité', True),
))
