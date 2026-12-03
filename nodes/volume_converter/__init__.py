from unit_conversion import unit_node


UNITS = {'Litre (L)': 1.0,
 'Millilitre (ml/cc)': 0.001,
 'Mètre cube (m³)': 1000.0,
 'Centilitre (cL)': 0.01,
 'Décilitre (dL)': 0.1,
 'Hectolitre (hL)': 100.0,
 'Gallon US (gal)': 3.78541,
 'Gallon Impérial (gal)': 4.54609,
 'Quart US (qt)': 0.946353,
 'Pinte US (pt)': 0.473176,
 'Pinte Impériale (pt)': 0.568261,
 'Cup US': 0.236588,
 'Fluid Ounce US (fl oz)': 0.0295735,
 'Fluid Ounce Impérial (fl oz)': 0.0284131,
 'Cuillère à soupe (15ml)': 0.015,
 'Cuillère à café (5ml)': 0.005,
 'Baril de pétrole (bbl)': 158.987,
 'Stère (bois)': 1000.0,
 'Pied cube (ft³)': 28.3168,
 'Pouce cube (in³)': 0.0163871}


NODE = unit_node('Convertir un volume', UNITS, 'Litre (L)', 'Millilitre (ml/cc)')
