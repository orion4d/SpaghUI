# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
import torch
import numpy as np
import struct

class OrionAudioSteganoEncrypt:
    """
    Cache du TEXTE dans l'AUDIO (Méthode LSB - Least Significant Bit).
    - Capacité énorme (env. 10 Ko par seconde d'audio stéréo).
    - 100% Inaudible.
    - ⚠️ Nécessite export WAV (Lossless). Le MP3 détruit les données.
    """


    def inject_text(self, carrier_audio, text, mode_security):
        waveform = carrier_audio['waveform'] # [Batch, Chan, Samples]
        sample_rate = carrier_audio['sample_rate']
        
        # Copie pour ne pas modifier l'original
        # On travaille sur le premier élément du batch
        if waveform.dim() == 3: 
            audio_tensor = waveform[0].clone()
        else:
            audio_tensor = waveform.clone()

        # 1. Conversion Float32 (-1..1) -> Int16 (-32768..32767)
        # C'est nécessaire pour manipuler les bits
        audio_int16 = (audio_tensor.cpu().numpy() * 32767).astype(np.int16)
        
        # Aplatir pour traiter comme un flux continu de samples
        flat_audio = audio_int16.flatten()
        total_samples = flat_audio.size
        
        # 2. Préparation des Données
        # Encodage UTF-8
        data_bytes = text.encode('utf-8', errors='replace')
        data_len = len(data_bytes)
        
        # Header : Magic (4o) + Length (4o) = 8 octets
        # Magic "O4DA" (Orion 4D Audio)
        header = struct.pack('<4sI', b'O4DA', data_len)
        full_payload = header + data_bytes
        
        # Bits par sample
        bps = 1 if "1 bit" in mode_security else 2
        
        # Capacité nécessaire (en samples)
        # Chaque octet (8 bits) a besoin de 8/bps samples
        needed_samples = len(full_payload) * (8 // bps)
        
        if needed_samples > total_samples:
            print(f"❌ Capacity error: need {needed_samples} samples, have {total_samples}")
            return (carrier_audio,) # Retourne l'original sans modif
            
        # 3. Injection LSB
        payload_bits = []
        for byte in full_payload:
            for i in range(8):
                payload_bits.append((byte >> (7-i)) & 1)
        
        # Conversion liste bits -> numpy array pour vitesse
        bits_np = np.array(payload_bits, dtype=np.int16)
        
        # On modifie les samples
        # Masque pour effacer le bit de poids faible : & 0xFFFE (..1110)
        # Ou & 0xFFFC (..1100) pour 2 bits
        
        if bps == 1:
            # On prend les N premiers samples
            target_samples = flat_audio[:len(bits_np)]
            # Clear LSB (x & ~1) | bit
            flat_audio[:len(bits_np)] = (target_samples & ~1) | bits_np
        else:
            # Mode 2 bits (High Density) - Un peu plus risqué pour l'audio mais double capacité
            # On groupe les bits par 2
            # (Non implémenté simple ici pour rester robuste -> On reste sur 1 bit fiable)
            # Pour l'instant, fallback sur 1 bit pour la sécurité des données
            target_samples = flat_audio[:len(bits_np)]
            flat_audio[:len(bits_np)] = (target_samples & ~1) | bits_np

        # 4. Reconstruction
        # Int16 -> Float32
        modified_audio = flat_audio.reshape(audio_int16.shape).astype(np.float32) / 32767.0
        
        # Remise en forme Tensor [1, Chan, Samples]
        out_tensor = torch.from_numpy(modified_audio).unsqueeze(0)
        
        return ({"waveform": out_tensor, "sample_rate": sample_rate},)
