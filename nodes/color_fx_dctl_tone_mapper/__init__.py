from metanode_color import effect
from utility_fields import choice, flag, number


NODE = effect('dctl_tone_mapper', 'Tone mapping DCTL FX', (
    choice('mode', 'Mode', 'Filmic Soft', [('Filmic Soft', 'Filmic Soft'), ('Filmic Strong', 'Filmic Strong'), ('ACES Approx', 'ACES Approx'), ('Reinhard', 'Reinhard'), ('Cineon-ish', 'Cineon-ish')]),
    number('exposure', 'Exposition (IL)', 0.0, minimum=-5.0, maximum=5.0, step=0.01),
    number('contrast', 'Contraste', 1.0, minimum=0.0, maximum=3.0, step=0.01),
    number('pivot', 'Pivot', 0.18, minimum=0.01, maximum=1.0, step=0.001),
    number('highlight_rolloff', 'Compression des hautes lumières', 0.65, minimum=0.0, maximum=2.0, step=0.01),
    number('shadow_lift', 'Relèvement des ombres', 0.0, minimum=-1.0, maximum=1.0, step=0.01),
    number('black_floor', 'Niveau de noir', 0.0, minimum=0.0, maximum=0.25, step=0.001),
    number('saturation', 'Saturation', 1.0, minimum=0.0, maximum=3.0, step=0.01),
    flag('preserve_luminosity', 'Préserver la luminosité', False),
    number('strength', 'Intensité', 1.0, minimum=0.0, maximum=2.0, step=0.01),
    flag('clamp_output', 'Limiter la sortie', True),
))
