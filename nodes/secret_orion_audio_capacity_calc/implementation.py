# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.


class OrionAudioCapacityCalc:
    """
    Estime combien de caractères peuvent être cachés dans cet audio.
    """


    def calc_capacity(self, audio):
        waveform = audio['waveform']
        if waveform.dim() == 3: waveform = waveform[0]
        
        # Nombre total d'échantillons (Samples * Channels)
        total_samples = waveform.numel()
        
        # En mode 1 bit LSB : 1 sample = 1 bit
        # 8 samples = 1 octet (char)
        # Header = 8 octets (64 samples)
        
        available_bytes = (total_samples - 64) // 8
        
        if available_bytes < 0: available_bytes = 0
        
        # Formatage lisible
        if available_bytes > 1024*1024:
            size_str = f"{available_bytes / (1024*1024):.2f} MB"
        elif available_bytes > 1024:
            size_str = f"{available_bytes / 1024:.2f} KB"
        else:
            size_str = f"{available_bytes} Bytes"
            
        info = f"Audio Duration: {waveform.shape[1] / audio['sample_rate']:.1f}s\n"
        info += f"Total Samples: {total_samples}\n"
        info += f"Max Storage Capacity: {size_str}\n"
        info += "(Requires WAV export)"
        
        return (available_bytes, info)
