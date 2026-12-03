from utility_fields import utility


def process(*, execution_number):
    return execution_number


NODE = utility("Numéro d’exécution", "Valeurs", process, uses_execution_number=True, icon="#",
               description="Compte les lancements depuis le démarrage du serveur.")
