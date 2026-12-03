from utility_fields import slot, utility


NODE = utility("Dossier en texte", "Dossiers", str, (slot("directory", "Dossier", "directory"),),
               (("out", "Chemin", "text"),), icon="T")
