# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.


class EncodeHex:
    
    def encode(self, text):
        # Conversion String -> Bytes -> Hex
        hex_output = text.encode('utf-8').hex()
        
        # Formatage joli : on ajoute un espace tous les 2 caractères (ex: "4a 2b 3c")
        formatted = " ".join(hex_output[i:i+2] for i in range(0, len(hex_output), 2))
        return (formatted,)
