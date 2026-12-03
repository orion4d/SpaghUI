from metanode_color import effect
from utility_fields import choice, flag, number


NODE = effect('hsl', 'Teinte, saturation et luminosité FX', (
    choice('target', 'Gamme de teintes', 'Master', [('Master', 'Toutes'), ('Reds', 'Rouges'), ('Yellows', 'Jaunes'), ('Greens', 'Verts'), ('Cyans', 'Cyans'), ('Blues', 'Bleus'), ('Magentas', 'Magentas')]),
    number('hue', 'Teinte', 0.0, minimum=-180.0, maximum=180.0, step=1.0),
    number('saturation', 'Saturation', 0.0, minimum=-100.0, maximum=100.0, step=1.0),
    number('lightness', 'Luminosité', 0.0, minimum=-100.0, maximum=100.0, step=1.0),
    flag('colorize', 'Coloriser', False),
    number('colorize_hue', 'Teinte de colorisation', 0.0, minimum=0.0, maximum=360.0, step=1.0),
    number('colorize_saturation', 'Saturation de colorisation', 25.0, minimum=0.0, maximum=100.0, step=1.0),
))
