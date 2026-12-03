# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
from nodes.secret_decode_base64.implementation import base64


class EncodeBase64:
    
    def encode(self, text):
        encoded = base64.b64encode(text.encode('utf-8')).decode('ascii')
        return (encoded,)
