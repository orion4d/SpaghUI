# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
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
            try:
                text_out = decompressed_data.decode('utf-8')
                status = "✅ Success (Gzip Decoded)"
            except:
                # Si c'est du binaire pur
                text_out = decompressed_data.decode('latin-1')
                status = "⚠️ Binary Data (Latin-1)"
                
            return (text_out, status)
            
        except Exception as e:
            # Si Gzip échoue, c'est que l'audio a été altéré (volume, compression MP3, etc.)
            return ("", f"❌ Failed: Audio corrupted or not AudioCrypt format. ({str(e)})")
