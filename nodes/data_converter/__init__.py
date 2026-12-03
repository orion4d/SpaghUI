from unit_conversion import unit_node


UNITS = {'Octet (Byte)': 1.0,
 'Bit (b)': 0.125,
 'Kilo-octet (KB, 10³ B)': 1000.0,
 'Méga-octet (MB, 10⁶ B)': 1000000.0,
 'Giga-octet (GB, 10⁹ B)': 1000000000.0,
 'Téra-octet (TB, 10¹² B)': 1000000000000.0,
 'Péta-octet (PB, 10¹⁵ B)': 1000000000000000.0,
 'Kibioctet (KiB, 2¹⁰ B)': 1024.0,
 'Mébioctet (MiB, 2²⁰ B)': 1048576.0,
 'Gibioctet (GiB, 2³⁰ B)': 1073741824.0,
 'Tébioctet (TiB, 2⁴⁰ B)': 1099511627776.0,
 'Pébioctet (PiB, 2⁵⁰ B)': 1125899906842624.0}


NODE = unit_node('Convertir des unités de données', UNITS, 'Méga-octet (MB, 10⁶ B)', 'Mébioctet (MiB, 2²⁰ B)')
