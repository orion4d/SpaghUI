# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
from nodes.secret_orion_robust_audio_encoder.implementation import OrionModemEngine, torch


class OrionRobustAudioDecoder:


    def decode(self, audio, freq_mode):
        waveform = audio['waveform']
        sr = audio['sample_rate']
        
        # Mix to mono
        if waveform.dim() == 3: waveform = waveform[0]
        if waveform.shape[0] > 1: waveform = torch.mean(waveform, dim=0)
        else: waveform = waveform.squeeze(0)
        
        audio_np = waveform.cpu().numpy()
        
        base_freq = 3000 if "Audible" in freq_mode else 14000
        engine = OrionModemEngine(sample_rate=sr)
        
        text, status = engine.decode_fsk_v9(audio_np, base_freq=base_freq, baud=50)
        
        if text is None: return ("", f"❌ {status}")
        return (text, f"✅ {status}")
