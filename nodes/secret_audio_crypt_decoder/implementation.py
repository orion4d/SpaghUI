# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
import zlib

from nodes.secret_audio_crypt_encoder.implementation import decompress, np


class AudioCryptDecoder:
    """
    AudioCrypt Decoder.
    - Lit l'amplitude brute pour retrouver les octets.
    - Décompresse le Gzip.
    - ⚠️ Très sensible : Ne fonctionne que si le fichier est intact (pas de changement de volume).
    """

    def decode(self, audio):
        waveform = audio['waveform']
        
        # Gestion des dimensions Tensor Orion4D
        if waveform.dim() == 3: 
            # [Batch, Channels, Samples] ou [Batch, Samples, Channels] ??
            # On prend généralement le canal 0
            waveform = waveform[0, 0, :] 
        elif waveform.dim() == 2:
            waveform = waveform[0, :]

        # Conversion Tensor -> Numpy Float32
        audio_data = waveform.cpu().numpy()

        # 1. Reverse PCM Mapping (Amplitude -> Byte)
        # Formule : ((Amplitude + 1.0) * 127.5)
        # On clip pour éviter les débordements
        byte_values = (audio_data + 1.0) * 127.5
        byte_values = np.round(byte_values).clip(0, 255).astype(np.uint8)
        
        payload_bytes = byte_values.tobytes()

        # 2. Décompression Gzip
        try:
            decompressed_data = decompress(payload_bytes, "gzip")
        except zlib.error:
            return ("", "❌ Failed: Corrupted audio or invalid AudioCrypt format.")
        except ValueError:
            return ("", "❌ Failed: Incomplete data or decompressed size exceeds the limit.")

        try:
            return (decompressed_data.decode("utf-8"), "✅ Success (Gzip Decoded)")
        except UnicodeDecodeError:
            return (decompressed_data.decode("latin-1"), "⚠️ Binary Data (Latin-1)")
