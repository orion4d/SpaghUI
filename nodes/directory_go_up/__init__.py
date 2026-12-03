from utility_fields import number, slot, utility


def process(directory, levels):
    return directory.parents[min(levels, len(directory.parents)) - 1] if levels and directory.parents else directory


NODE = utility("Remonter dans les dossiers", "Dossiers", process,
               (slot("directory", "Dossier", "directory"), number("levels", "Niveaux", 1, minimum=0, step=1)),
               (("out", "Dossier", "directory"),), icon="↑")
