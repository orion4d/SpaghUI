from pathlib import Path

from utility_fields import text, utility


PROJECT = Path(__file__).resolve().parents[2]


def process(value):
    directory = Path(value.strip()).expanduser()
    return directory if directory.is_absolute() else (PROJECT / directory).resolve()


NODE = utility("Dossier", "Valeurs", process,
               (text("path", "Chemin", socket=False, maximum=4096),),
               (("out", "Dossier", "directory"),), editor="directory", icon="▰")
