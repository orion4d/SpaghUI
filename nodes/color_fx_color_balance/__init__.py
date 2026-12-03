from metanode_color import effect
from utility_fields import choice, flag, number


NODE = effect('color_balance', 'Balance des couleurs FX', (
    choice('adjust_type', 'Gamme de tons', 'midtones', [('shadows', 'Ombres'), ('midtones', 'Tons moyens'), ('highlights', 'Hautes lumières')]),
    number('cyan_red', 'Cyan / rouge', 0.0, minimum=-100.0, maximum=100.0, step=1.0),
    number('magenta_green', 'Magenta / vert', 0.0, minimum=-100.0, maximum=100.0, step=1.0),
    number('yellow_blue', 'Jaune / bleu', 0.0, minimum=-100.0, maximum=100.0, step=1.0),
    flag('preserve_luminosity', 'Préserver la luminosité', True),
))
