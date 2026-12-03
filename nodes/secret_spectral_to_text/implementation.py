# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
from nodes.secret_text_to_spectral.implementation import OrionHighDensityModemV27, scipy, torch


class SpectralToText:

    def decode(self, audio, fec_strength):
        waveform = audio['waveform']
        sr = audio['sample_rate']
        
        if waveform.dim() == 3: waveform = waveform[0]
        if waveform.shape[0] > 1: waveform = torch.mean(waveform, dim=0)
        else: waveform = waveform.squeeze(0)
        
        modem = OrionHighDensityModemV27(sample_rate=44100, fec_bytes=fec_strength)
        signal = waveform.cpu().numpy()
        if sr != 44100:
            from math import gcd
            divisor = gcd(sr, 44100)
            signal = scipy.signal.resample_poly(signal, 44100 // divisor, sr // divisor)
        text, status = modem.decode(signal)
        return (text, status)
