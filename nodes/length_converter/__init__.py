from unit_conversion import unit_node


UNITS = {'Mètre (m)': 1.0,
 'Centimètre (cm)': 0.01,
 'Millimètre (mm)': 0.001,
 'Kilomètre (km)': 1000.0,
 'Décimètre (dm)': 0.1,
 'Micromètre (µm)': 1e-06,
 'Nanomètre (nm)': 1e-09,
 'Angstrom (Å)': 1e-10,
 'Picomètre (pm)': 1e-12,
 'Femtomètre (fm)': 1e-15,
 'Pouce (in)': 0.0254,
 'Pied (ft)': 0.3048,
 'Yard (yd)': 0.9144,
 'Mile (mi)': 1609.344,
 'Mille marin (NM)': 1852.0,
 'Année-lumière (al)': 9461000000000000.0,
 'Parsec (pc)': 3.086e+16,
 'Unité Astronomique (ua)': 149600000000.0,
 'Rayon terrestre (RT)': 6371000.0,
 'Longueur de Planck (lₚ)': 1.616e-35,
 'Lieue (4km)': 4000.0,
 'Toise (1.95m)': 1.949,
 'Aune (1.2m)': 1.188}


NODE = unit_node('Convertir une longueur', UNITS, 'Mètre (m)', 'Centimètre (cm)')
