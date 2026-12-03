# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
class DecodeHex:
    
    def decode(self, hex_str):
        try:
            # Nettoyage : on enlève les espaces et les sauts de ligne pour avoir une chaîne pure
            clean_hex = "".join(hex_str.split())
            
            # Conversion Hex -> Bytes -> String
            decoded = bytes.fromhex(clean_hex).decode('utf-8')
            return (decoded,)
        except Exception as e:
            return (f"Erreur Hex: {str(e)}",)
