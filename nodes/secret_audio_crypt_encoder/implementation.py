# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
import torch
import numpy as np
import scipy.io.wavfile
import os
import media_files as folder_paths
import gzip
from media_files import decompress
import io
from datetime import datetime

class AudioCryptEncoder:
    """
    AudioCrypt Encoder (Portage Orion4D).
    - Technologie : PCM Mapping (Amplitude directe).
    - Méthode : 1 octet = 1 échantillon audio (Int16).
    - Compression : Gzip natif.
    - Usage : Stockage de fichiers uniquement (Fragile au re-sampling/volume).
    """

    def encode(self, text, filename_prefix, sub_folder):
        # 1. Conversion Texte -> Bytes
        if isinstance(text, str):
            raw_bytes = text.encode('utf-8')
        else:
            raw_bytes = text # Cas binaire

        # 2. Compression Gzip (Comme le script original)
        compressed_data = gzip.compress(raw_bytes)
        print(f"🔊 AudioCrypt: {len(raw_bytes)} bytes -> {len(compressed_data)} bytes (Gzip).")

        # 3. PCM Mapping (Byte -> Amplitude)
        # Formule : ((Byte / 127.5) - 1.0) * 32767
        data_as_uint8 = np.frombuffer(compressed_data, dtype=np.uint8)
        normalized_data = (data_as_uint8.astype(np.float32) / 127.5) - 1.0
        audio_pcm = (normalized_data * 32767).astype(np.int16)

        # 4. Sauvegarde WAV (Obligatoire pour conserver le Int16 exact)
        output_dir = folder_paths.get_output_directory()
        full_output_dir = os.path.join(output_dir, sub_folder)
        if not os.path.exists(full_output_dir):
            os.makedirs(full_output_dir)

        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        filename = f"{filename_prefix}_{timestamp}.wav"
        file_path = os.path.join(full_output_dir, filename)

        # On force 44100Hz mono
        scipy.io.wavfile.write(file_path, 44100, audio_pcm)
        print(f"💾 AudioCrypt Saved: {file_path}")

        # 5. Conversion pour Orion4D (Preview)
        # Audio float32 avec dimensions lot, canaux et échantillons.
        # On normalise entre -1 et 1 pour le tensor
        tensor_audio = torch.from_numpy(normalized_data).float()
        tensor_audio = tensor_audio.unsqueeze(0).unsqueeze(0) # [1, 1, N]
        
        return ({"waveform": tensor_audio, "sample_rate": 44100}, file_path)
