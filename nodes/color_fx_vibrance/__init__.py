from metanode_color import effect
from utility_fields import flag, number


NODE = effect('vibrance', 'Vibrance FX', (
    number('vibrance', 'Vibrance', 0.0, minimum=-100.0, maximum=100.0, step=1.0),
    number('saturation', 'Saturation', 0.0, minimum=-100.0, maximum=100.0, step=1.0),
    flag('protect_skin_tones', 'Préserver les tons chair', True),
    number('strength', 'Intensité', 1.0, minimum=0.0, maximum=2.0, step=0.01),
))
