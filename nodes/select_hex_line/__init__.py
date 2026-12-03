import csv
import io
import random

from media_files import upload_path
from utility_fields import choice, control, number, text, utility


def process(hex_list, file, mode, line_number, seed):
    if file:
        path = upload_path(file)
        if path.suffix not in {".txt", ".csv"}:
            raise ValueError("Importe une liste TXT ou CSV.")
        raw = path.read_bytes()
        try:
            hex_list = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            hex_list = raw.decode("cp1252", errors="replace")
        if path.suffix == ".csv":
            header = hex_list.split("\n", 1)[0]
            delimiter = ";" if ";" in header and "," not in header else ","
            hex_list = "\n".join(delimiter.join(row) for row in csv.reader(io.StringIO(hex_list), delimiter=delimiter))
    lines = [line.strip() for line in hex_list.strip().splitlines()]
    if mode == "random":
        candidates = [line for line in lines if line]
        return random.Random(None if seed < 0 else seed).choice(candidates) if candidates else "#000000"
    return lines[line_number - 1] if 0 < line_number <= len(lines) else "#000000"


NODE = utility(
    "Sélectionner une ligne hexa", "Couleurs", process,
    (text("hex_list", "Liste hexa", multiline=True),
     control("file", "Fichier TXT ou CSV", "file", "", socket=False, accept=".txt,.csv"),
     choice("mode", "Mode", "selected", [("selected", "Par numéro"), ("random", "Aléatoire")]),
     number("line_number", "Ligne", 1, minimum=1, step=1),
     number("seed", "Graine (−1 = automatique)", -1, minimum=-1, maximum=2**53 - 1, step=1)),
    (("out", "Ligne", "text"),), icon="T",
    volatile=lambda params: params.get("mode") == "random",
)
