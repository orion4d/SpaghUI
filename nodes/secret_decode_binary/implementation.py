# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
class DecodeBinary:
    
    def decode(self, binary_str):
        try:
            # Nettoie espaces/nouvelles lignes
            clean_bin = ''.join(c for c in binary_str if c in '01')
            # Pad à multiple de 8
            pad_len = (8 - len(clean_bin) % 8) % 8
            clean_bin += '0' * pad_len
            # Découpe 8 bits
            bytes_list = [clean_bin[i:i+8] for i in range(0, len(clean_bin), 8)]
            text = ''.join(chr(int(b, 2)) for b in bytes_list)
            return (text,)
        except Exception as e:
            return ("Erreur binaire: " + str(e),)
