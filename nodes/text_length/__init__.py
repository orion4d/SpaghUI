from utility_fields import text, utility


NODE = utility("Longueur du texte", "Texte", len, (text("text", "Texte"),),
               (("out", "Caractères", "number"),), icon="T")
