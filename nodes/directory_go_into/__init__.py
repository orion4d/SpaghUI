from pathlib import Path

from utility_fields import slot, text, utility


def process(directory, *folders):
    for name in folders:
        if name:
            child = Path(name)
            if child.anchor:
                raise ValueError("Enter a relative subfolder path.")
            directory /= child
    return directory


NODE = utility("Entrer dans un dossier", "Dossiers", process,
               (slot("directory", "Dossier", "directory"), text("folder_1", "Sous-dossier 1"),
                *(text(f"folder_{index}", f"Sous-dossier {index}", None) for index in range(2, 11))),
               (("out", "Dossier", "directory"),), icon="▰")
