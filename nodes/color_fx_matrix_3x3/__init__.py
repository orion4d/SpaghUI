from metanode_color import effect
from utility_fields import flag, number


NODE = effect('matrix_3x3', 'Matrice 3 × 3 FX', (
    number('m00', 'M00', 1.0, minimum=-3.0, maximum=3.0, step=0.001),
    number('m01', 'M01', 0.0, minimum=-3.0, maximum=3.0, step=0.001),
    number('m02', 'M02', 0.0, minimum=-3.0, maximum=3.0, step=0.001),
    number('m10', 'M10', 0.0, minimum=-3.0, maximum=3.0, step=0.001),
    number('m11', 'M11', 1.0, minimum=-3.0, maximum=3.0, step=0.001),
    number('m12', 'M12', 0.0, minimum=-3.0, maximum=3.0, step=0.001),
    number('m20', 'M20', 0.0, minimum=-3.0, maximum=3.0, step=0.001),
    number('m21', 'M21', 0.0, minimum=-3.0, maximum=3.0, step=0.001),
    number('m22', 'M22', 1.0, minimum=-3.0, maximum=3.0, step=0.001),
    number('offset_r', 'Décalage rouge', 0.0, minimum=-1.0, maximum=1.0, step=0.001),
    number('offset_g', 'Décalage vert', 0.0, minimum=-1.0, maximum=1.0, step=0.001),
    number('offset_b', 'Décalage bleu', 0.0, minimum=-1.0, maximum=1.0, step=0.001),
    number('strength', 'Intensité', 1.0, minimum=0.0, maximum=2.0, step=0.01),
    flag('preserve_luminosity', 'Préserver la luminosité', False),
    flag('clamp_output', 'Limiter la sortie', True),
))
