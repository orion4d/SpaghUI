# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
import torch
import numpy as np
import scipy.signal

class TextToAFSK:
    """
    Encodeur AFSK V2.
    - Gestion intelligente des fréquences pour le 2400 bauds.
    - <= 1200 : Standard Bell 202 (1200/2200 Hz).
    - >= 2400 : Hautes fréquences (3000/5000 Hz) pour tenir la cadence.
    """
    


    def encode_afsk(self, text, baud_rate, sample_rate, volume):
        baud = int(baud_rate.split(" ")[0])
        
        # --- LOGIQUE DE FREQUENCE ---
        if baud >= 2400:
            # Mode Haute Vitesse : Il faut des ondes courtes pour entrer dans des bits courts
            space_freq = 3000.0 # 0
            mark_freq = 5000.0  # 1
        else:
            # Mode Standard (Bell 202)
            mark_freq = 1200.0  # 1
            space_freq = 2200.0 # 0

        # Protocole Série 8N1
        bits = []
        # Preamble (Sync)
        preamble_bits = int(baud * 0.5) 
        bits.extend([1] * preamble_bits)
        
        data_bytes = text.encode('utf-8', 'ignore')
        
        for byte in data_bytes:
            bits.append(0) # Start
            for i in range(8):
                bit = (byte >> i) & 1
                bits.append(bit)
            bits.append(1) # Stop
            
        bits.extend([1] * 20) # Tail
        
        # Génération
        samples_per_bit = int(sample_rate / baud)
        total_samples = len(bits) * samples_per_bit
        
        # Matrice de fréquences
        freqs = np.zeros(total_samples)
        for i, bit in enumerate(bits):
            start = i * samples_per_bit
            end = start + samples_per_bit
            f = mark_freq if bit == 1 else space_freq
            freqs[start:end] = f
            
        # Intégration Phase continue
        phases = 2 * np.pi * np.cumsum(freqs) / sample_rate
        audio_data = np.sin(phases) * volume
        
        audio_tensor = torch.from_numpy(audio_data.astype(np.float32)).unsqueeze(0).unsqueeze(0)
        return ({"waveform": audio_tensor, "sample_rate": sample_rate},)
