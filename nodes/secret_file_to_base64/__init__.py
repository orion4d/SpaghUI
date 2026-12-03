import base64

from media_files import upload_path
from utility_fields import control, utility


def process(file):
    data = upload_path(file).read_bytes()
    return base64.b64encode(data).decode("ascii"), len(data)


NODE = utility("Importer un fichier en Base64", "Fichiers", process,
               (control("file", "Fichier", "file", "", socket=False),),
               (("out_0", "Base64", "text"), ("out_1", "Octets", "number")), category="Secret Agent")
