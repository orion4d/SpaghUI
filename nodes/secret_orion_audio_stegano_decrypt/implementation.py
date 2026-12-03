# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
from nodes.secret_orion_audio_stegano_encrypt.implementation import np, struct


class OrionAudioSteganoDecrypt:
    """
    Extrait le texte caché dans un fichier WAV (LSB).
    """


    def extract_text(self, audio):
        waveform = audio['waveform']
        if waveform.dim() == 3: waveform = waveform[0]
        
        # 1. Conversion Float -> Int16
        # Il est CRITIQUE que les valeurs soient EXACTEMENT celles sauvées
        # Le format WAV le garantit. Le MP3 non.
        audio_int16 = (waveform.cpu().numpy() * 32767).round().astype(np.int16)
        flat_audio = audio_int16.flatten()
        
        # 2. Extraction des LSB
        # On extrait d'abord le Header (8 octets = 64 bits = 64 samples)
        if len(flat_audio) < 64: return ("Error: Audio too short",)
        
        header_bits = flat_audio[:64] & 1
        
        # Reconstruction bytes
        header_bytes = bytearray()
        for i in range(0, 64, 8):
            byte = 0
            for b in range(8):
                byte = (byte << 1) | header_bits[i+b]
            header_bytes.append(byte)
            
        try:
            magic, data_len = struct.unpack('<4sI', header_bytes)
        except:
            return ("Error: No Header found (Is this a WAV file?)",)
            
        if magic != b'O4DA':
            return (f"Error: Invalid Magic {magic}. Expected 'O4DA'.",)
            
        # 3. Extraction Payload
        total_bits_needed = data_len * 8
        total_samples_needed = 64 + total_bits_needed
        
        if total_samples_needed > len(flat_audio):
            return ("Error: Data incomplete or truncated.",)
            
        payload_samples = flat_audio[64 : total_samples_needed]
        payload_bits = payload_samples & 1
        
        data_out = bytearray()
        # Pack bits to bytes (optimisé)
        # On peut le faire par blocs
        bits_str = "".join(map(str, payload_bits)) # Un peu lent mais sûr
        
        # Méthode plus rapide via numpy packing ? 
        # np.packbits fonctionne sur uint8 (8 bits), ici on a 1 bit par int16.
        # Boucle simple :
        for i in range(0, len(payload_bits), 8):
            chunk = payload_bits[i:i+8]
            val = 0
            for bit in chunk: val = (val << 1) | bit
            data_out.append(val)
            
        try:
            text = data_out.decode('utf-8')
            return (text,)
        except:
            return (f"Error decoding UTF-8. Raw len: {len(data_out)}",)
