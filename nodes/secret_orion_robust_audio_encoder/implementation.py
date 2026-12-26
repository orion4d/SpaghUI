# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
import torch
import numpy as np
import scipy.signal

# Dépendance optionnelle (OFDM seulement)
try:
    import reedsolo
    RS_AVAILABLE = True
except ImportError:
    RS_AVAILABLE = False

class OrionModemEngine:
    def __init__(self, sample_rate=44100):
        self.fs = int(sample_rate)

    # --- FILTRES DSP ---
    def normalize(self, audio):
        """Booste le volume au max sans saturer pour aider la détection"""
        m = np.max(np.abs(audio))
        if m > 0: return audio / m
        return audio

    def butter_bandpass_filter(self, data, lowcut, highcut, order=4):
        nyq = 0.5 * self.fs
        low = lowcut / nyq
        high = highcut / nyq
        if low <= 0: low = 0.001
        if high >= 1: high = 0.999
        b, a = scipy.signal.butter(order, [low, high], btype='band')
        return scipy.signal.filtfilt(b, a, data)

    # ==========================================================================
    # PROTOCOLE FSK V9 (Military Sync)
    # ==========================================================================
    def encode_fsk_v9(self, text, base_freq=3000, baud=50):
        # 1. Message
        data = text.encode('utf-8', errors='ignore')
        # Header: Magic (4 bytes) + Len (2 bytes)
        # Magic = 0x1A 0x2B 0x3C 0x4D (Pattern unique peu probable dans la musique)
        header = b'\x1A\x2B\x3C\x4D' + len(data).to_bytes(2, 'big')
        payload = header + data
        
        bits = []
        for b in payload:
            for i in range(8): bits.append((b >> (7-i)) & 1)

        # 2. Paramètres ondes
        # Ecart de fréquence plus large pour mieux distinguer 0 et 1
        freq_0 = base_freq
        freq_1 = base_freq + 600 
        
        samples_per_bit = int(self.fs / baud)
        t = np.linspace(0, samples_per_bit/self.fs, samples_per_bit, endpoint=False)
        
        # Envelope trapézoïdale pour éviter les clics mais garder de l'énergie
        env = np.ones_like(t)
        fade = int(samples_per_bit * 0.1)
        env[:fade] = np.linspace(0, 1, fade)
        env[-fade:] = np.linspace(1, 0, fade)
        
        w0 = np.sin(2 * np.pi * freq_0 * t) * env
        w1 = np.sin(2 * np.pi * freq_1 * t) * env
        
        # 3. Assemblage
        sig = []
        # Silence amorce (0.2s)
        sig.append(np.zeros(int(self.fs * 0.2)))
        
        for b in bits:
            sig.append(w1 if b else w0)
            
        sig.append(np.zeros(int(self.fs * 0.2)))
        
        return np.concatenate(sig).astype(np.float32)

    def decode_fsk_v9(self, audio, base_freq=3000, baud=50):
        # 1. Nettoyage violent
        # On ne garde que la bande de fréquences du modem
        # Cela supprime 90% de la musique qui perturbe le signal
        clean = self.butter_bandpass_filter(audio, base_freq-200, base_freq+1000)
        clean = self.normalize(clean) # Boost le signal modem restant
        
        samples_per_bit = int(self.fs / baud)
        freq_0 = base_freq
        freq_1 = base_freq + 600
        
        # 2. Sync Search (Pattern Matching sur le Magic Header)
        # On cherche la signature b'\x1A\x2B\x3C\x4D'
        # On génère l'onde idéale de ce header
        magic_bits = []
        for b in b'\x1A\x2B\x3C\x4D':
            for i in range(8): magic_bits.append((b >> (7-i)) & 1)
            
        t_bit = np.linspace(0, samples_per_bit/self.fs, samples_per_bit, endpoint=False)
        w0 = np.sin(2 * np.pi * freq_0 * t_bit)
        w1 = np.sin(2 * np.pi * freq_1 * t_bit)
        
        ref_sig = np.concatenate([w1 if b else w0 for b in magic_bits])
        
        # Corrélation croisée
        corr = scipy.signal.correlate(clean, ref_sig, mode='valid')
        peaks = np.abs(corr)
        best_idx = np.argmax(peaks)
        peak_val = peaks[best_idx]
        
        # Seuil de confiance
        if peak_val < 5.0: return None, f"Signal not found (weak: {peak_val:.1f})"
        
        # 3. Décodage
        # On se place juste après le header Magic
        start_ptr = best_idx + len(ref_sig)
        decoded_bits = []
        
        # On lit tant qu'il y a du son
        max_bits = (len(clean) - start_ptr) // samples_per_bit
        
        for i in range(max_bits):
            chunk = clean[start_ptr + i*samples_per_bit : start_ptr + (i+1)*samples_per_bit]
            # Comparaison d'énergie (Dot Product)
            e0 = np.sum(chunk * w0)
            e1 = np.sum(chunk * w1)
            decoded_bits.append(1 if e1 > e0 else 0)
            
        # Reconstitution Bytes
        data = bytearray()
        curr = 0
        for i, b in enumerate(decoded_bits):
            curr = (curr << 1) | b
            if (i+1) % 8 == 0:
                data.append(curr)
                curr = 0
                
        return self._decode_message(data)

    @staticmethod
    def _decode_message(data):
        # Lecture Longueur (2 bytes)
        if len(data) < 2: return None, "Header truncated"
        msg_len = (data[0] << 8) | data[1]
        
        if msg_len > 10000 or msg_len <= 0:
            return None, f"Invalid length detected: {msg_len} (possible noise)"
            
        if len(data) < 2 + msg_len:
            return None, f"Incomplete data (expected: {msg_len}, received: {len(data)-2})"
            
        payload = data[2 : 2+msg_len]
        try:
            return payload.decode('utf-8'), "FSK Success"
        except UnicodeDecodeError:
            return None, "UTF-8 Error"

# ==============================================================================
# NODES
# ==============================================================================

class OrionRobustAudioEncoder:


    def encode_mix(self, carrier_audio, text, freq_mode, volume):
        c_wave = carrier_audio['waveform']
        sr = carrier_audio['sample_rate']
        if c_wave.dim() == 3: c_wave = c_wave[0]
        c_np = c_wave.cpu().numpy()
        
        # Config Fréquence
        base_freq = 3000 if "Audible" in freq_mode else 14000
        baud = 50 # Vitesse modérée pour sécurité
        
        engine = OrionModemEngine(sample_rate=sr)
        
        # Calcul prévisionnel
        bits_needed = (len(text) + 6) * 8 # +6 bytes headers
        duration_needed = bits_needed / baud + 0.5 # +silence
        audio_dur = c_np.shape[1] / sr
        
        if duration_needed > audio_dur:
            raise ValueError(f"❌ TEXTE TROP LONG! Besoin de {duration_needed:.1f}s, Audio fait {audio_dur:.1f}s.")

        # Génération
        sig = engine.encode_fsk_v9(text, base_freq=base_freq, baud=baud)
        
        # Mixage Ducking (On baisse la musique quand le modem parle)
        out = c_np.copy()
        sig_len = len(sig)
        
        # Appliquer le volume
        sig = sig * volume
        
        # Ducking de la musique (réduction à 20% pendant le message)
        duck_factor = 0.2
        if out.shape[0] > 1: # Stéréo
            out[0, :sig_len] *= duck_factor
            out[1, :sig_len] *= duck_factor
            out[0, :sig_len] += sig
            out[1, :sig_len] += sig
        else: # Mono
            out[0, :sig_len] *= duck_factor
            out[0, :sig_len] += sig
            
        # Hard Clip Limiter (Vital pour WAV int16)
        # Si on dépasse 1.0, le WAV sauvegarde du bruit numérique
        np.clip(out, -1.0, 1.0, out=out)
            
        return ({"waveform": torch.from_numpy(out).unsqueeze(0), "sample_rate": sr}, f"Encoded V9 ({freq_mode})")
