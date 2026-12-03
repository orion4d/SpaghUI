# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
from nodes.secret_text_to_ofdm.implementation import OrionOFDMModemFinal, torch


class OFDMToText:

    def decode(self, audio, fec_strength):
        waveform = audio['waveform']
        if waveform.dim() == 3: waveform = waveform[0]
        if waveform.shape[0] > 1: waveform = torch.mean(waveform, dim=0)
        else: waveform = waveform.squeeze(0)
        sig_np = waveform.cpu().numpy()
        
        modem = OrionOFDMModemFinal(fec_bytes=fec_strength)
        text, status = modem.decode(sig_np)
        return (text, status)
