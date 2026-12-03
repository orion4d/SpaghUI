# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
import base64

class DecodeBase64:
    
    def decode(self, text_b64):
        try:
            decoded = base64.b64decode(text_b64).decode('utf-8')
            return (decoded,)
        except Exception as e:
            return ("Erreur: " + str(e),)
