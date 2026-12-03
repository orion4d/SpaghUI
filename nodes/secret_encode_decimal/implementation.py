# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
class EncodeDecimal:
    
    def encode(self, text):
        # Convertit chaque caractère en son code ASCII (ex: 'A' -> '65')
        # Séparé par des espaces
        encoded = " ".join(str(ord(c)) for c in text)
        return (encoded,)
