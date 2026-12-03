from unit_conversion import unit_node


UNITS = {'Seconde (s)': 1.0,
 'Milliseconde (ms)': 0.001,
 'Microseconde (µs)': 1e-06,
 'Nanoseconde (ns)': 1e-09,
 'Picoseconde (ps)': 1e-12,
 'Temps de Planck (tₚ)': 5.391e-44,
 'Minute (min)': 60.0,
 'Heure (h)': 3600.0,
 'Jour (d)': 86400.0,
 'Semaine (sem)': 604800.0,
 'Mois (30.44j)': 2629746.0,
 'Année (365.24j)': 31556952.0,
 'Année julienne (365.25j)': 31557600.0,
 'Décennie': 315569520.0,
 'Siècle': 3155695200.0}


NODE = unit_node('Convertir une durée', UNITS, 'Seconde (s)', 'Minute (min)')
