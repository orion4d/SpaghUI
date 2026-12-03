# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
from nodes.secret_orion_mass_storage_write.implementation import SYSTEM, np, struct


class OrionMassStorageRead:
    """
    Lecture Stockage Masse (V2).
    """


    def read_data(self, mass_storage_img, compression):
        # 1. Extraction Bytes
        img = (mass_storage_img[0].cpu().numpy() * 255.0).round().astype(np.uint8)
        flat = img.flatten().tobytes()
        
        # 2. Lecture Header (12 bytes)
        # PMS2 = 4 bytes, Len = 8 bytes
        if len(flat) < 12: return ("Error: Image too small",)
        
        magic, data_len = struct.unpack('<4sq', flat[:12])
        
        if magic != b'PMS2':
            # Fallback legacy ou erreur
            return (f"Error: Invalid Signature {magic}. Expected 'PMS2'.",)
            
        # 3. Extraction Payload exact
        # On ne lit que ce qui est nécessaire, on ignore le bruit/padding à la fin
        if 12 + data_len > len(flat):
            return ("Error: Data length in header exceeds image size",)
            
        payload = flat[12 : 12 + data_len]
        
        # 4. Décompression
        try:
            text = SYSTEM.decompress(payload, compression)
        except Exception as e:
            text = f"Error during decompression ({compression}): {e}"
            
        return (text,)
