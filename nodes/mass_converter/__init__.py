from unit_conversion import unit_node


UNITS = {'Gramme (g)': 1.0,
 'Kilogramme (kg)': 1000.0,
 'Milligramme (mg)': 0.001,
 'Microgramme (µg)': 1e-06,
 'Tonne (t)': 1000000.0,
 'Livre (lb)': 453.592,
 'Once (oz)': 28.3495,
 'Grain (gr)': 0.0648,
 'Stone (st)': 6350.29,
 'Tonne UK (long ton)': 1016050.0,
 'Tonne US (short ton)': 907185.0}


NODE = unit_node('Convertir une masse', UNITS, 'Gramme (g)', 'Kilogramme (kg)')
