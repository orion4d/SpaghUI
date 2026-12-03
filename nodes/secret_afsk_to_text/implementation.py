# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
from nodes.secret_text_to_afsk.implementation import np, scipy, torch


class AFSKToText:
    """
    Décodeur AFSK V2.
    S'adapte automatiquement aux fréquences hautes du 2400 bauds.
    """


    def decode_afsk(self, audio, baud_rate):
        waveform = audio['waveform']
        sample_rate = audio['sample_rate']
        if waveform.dim() == 3: waveform = waveform[0]
        if waveform.shape[0] > 1: waveform = torch.mean(waveform, dim=0)
        else: waveform = waveform.squeeze(0)
            
        signal = waveform.cpu().numpy()
        baud = int(baud_rate)
        
        # --- CONFIGURATION FILTRES ---
        if baud >= 2400:
            # Filtres pour le mode Turbo (3000/5000)
            # Space (0) = 3000 -> Filtre 2500-3500
            space_low, space_high = 2500, 3500
            # Mark (1) = 5000 -> Filtre 4500-5500
            mark_low, mark_high = 4500, 5500
        else:
            # Filtres Standards (1200/2200)
            # Mark (1) = 1200
            mark_low, mark_high = 900, 1500
            # Space (0) = 2200
            space_low, space_high = 1900, 2500
        
        # Fonction Filtre
        def butter_bandpass_filter(data, lowcut, highcut, fs, order=3):
            nyq = 0.5 * fs
            low = lowcut / nyq
            high = highcut / nyq
            if high >= 1.0: high = 0.99 # Sécurité Nyquist
            b, a = scipy.signal.butter(order, [low, high], btype='band')
            return scipy.signal.lfilter(b, a, data)

        # Application
        try:
            sig_mark = butter_bandpass_filter(signal, mark_low, mark_high, sample_rate)
            sig_space = butter_bandpass_filter(signal, space_low, space_high, sample_rate)
        except Exception as e:
            return (f"Erreur Filtre (Sample rate trop bas pour 2400 bauds ?): {e}",)
        
        # Enveloppe
        env_mark = np.abs(scipy.signal.hilbert(sig_mark))
        env_space = np.abs(scipy.signal.hilbert(sig_space))
        
        # Lissage
        window_size = max(1, int(sample_rate / baud / 2))
        env_mark = np.convolve(env_mark, np.ones(window_size)/window_size, mode='same')
        env_space = np.convolve(env_space, np.ones(window_size)/window_size, mode='same')
        
        # Décision
        binary_signal = (env_mark > env_space).astype(int)
        
        # UART Decoding
        samples_per_bit = int(sample_rate / baud)
        decoded_bytes = []
        i = 0
        
        while i < len(binary_signal) - samples_per_bit * 9:
            if binary_signal[i] == 0: # Start bit
                center = i + (samples_per_bit // 2)
                if binary_signal[center] == 0:
                    current_byte = 0
                    sample_idx = center + samples_per_bit
                    valid = True
                    for bit_idx in range(8):
                        if sample_idx >= len(binary_signal): 
                            valid = False; break
                        bit_val = binary_signal[sample_idx]
                        current_byte |= (bit_val << bit_idx)
                        sample_idx += samples_per_bit
                    
                    if valid:
                        decoded_bytes.append(current_byte)
                        i = sample_idx # Jump to stop bit
                    else:
                        i += 1
                else:
                    i += 1
            else:
                i += 1
                
        try:
            full_text = bytes(decoded_bytes).decode('utf-8', errors='ignore')
            return (full_text,)
        except Exception as e:
            return (f"Decoding Error: {e}",)
