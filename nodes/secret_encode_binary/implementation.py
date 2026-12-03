# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.


class EncodeBinary:
    
    def encode(self, text):
        binary = ' '.join(format(ord(c), '08b') for c in text)
        return (binary,)
