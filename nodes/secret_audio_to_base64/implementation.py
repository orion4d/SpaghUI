# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
import torch
import io
import base64
import numpy as np
import soundfile as sf
from media_files import decode_base64
from sound_values import load_audio

# ==============================================================================
# 1. AUDIO TO BASE64 (Encoder)
# ==============================================================================
class AudioToBase64:
    """
    Encode l'audio en chaîne de caractères Base64 (Format WAV container).
    Utilise 'soundfile' pour une compatibilité maximale.
    """


    def encode_audio(self, audio):
        # 1. Récupération des données
        waveform = audio['waveform']
        sample_rate = audio['sample_rate']
        
        # Gestion du Batch (on prend le premier élément si batch > 1)
        if waveform.dim() == 3: 
            # [Batch, Channel, Samples] -> [Channel, Samples]
            waveform = waveform[0]
            
        # Conversion Tensor -> Numpy
        audio_np = waveform.cpu().numpy()
        
        # Soundfile attend [Samples, Channels], PyTorch est [Channels, Samples]
        # Il faut transposer si nécessaire
        if audio_np.shape[0] < audio_np.shape[1]:
            audio_np = audio_np.T

        # 2. Ecriture en mémoire (Buffer WAV)
        buffer = io.BytesIO()
        # subtype='PCM_16' assure une compatibilité universelle (taille raisonnable)
        # format='WAV' est standard pour le RIFF header
        sf.write(buffer, audio_np, sample_rate, format='WAV', subtype='PCM_16')
        
        # 3. Encodage Base64
        audio_bytes = buffer.getvalue()
        b64_bytes = base64.b64encode(audio_bytes)
        b64_string = b64_bytes.decode('utf-8')
        
        return (b64_string,)


# ==============================================================================
# 2. BASE64 TO AUDIO (Decoder)
# ==============================================================================
