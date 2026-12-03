from metanode_color import effect
from utility_fields import choice, flag, number


NODE = effect('channel_mixer', 'Mélangeur de canaux FX', (
    choice('output_channel', 'Canal de sortie', 'Red', [('Red', 'Rouge'), ('Green', 'Vert'), ('Blue', 'Bleu')]),
    number('red_source', 'Rouge', 100.0, minimum=-200.0, maximum=200.0, step=1.0),
    number('green_source', 'Vert', 0.0, minimum=-200.0, maximum=200.0, step=1.0),
    number('blue_source', 'Bleu', 0.0, minimum=-200.0, maximum=200.0, step=1.0),
    number('constant', 'Constante', 0.0, minimum=-200.0, maximum=200.0, step=1.0),
    flag('monochrome', 'Monochrome', False),
    flag('preserve_luminosity', 'Préserver la luminosité', False),
))
