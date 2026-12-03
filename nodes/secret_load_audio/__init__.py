from media_files import upload_path
from sound_values import AUDIO_EXTENSIONS, load_audio
from utility_fields import control, utility


def process(file):
    return load_audio(upload_path(file))


NODE = utility("Importer un audio", "Audio", process,
               (control("file", "Fichier audio", "file", "", socket=False, accept=",".join(AUDIO_EXTENSIONS)),),
               (("out", "Audio", "audio"),), category="Secret Agent", editor="load-audio", icon="♫")
