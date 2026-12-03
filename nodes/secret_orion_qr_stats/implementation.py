# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.


class OrionQRStats:

    def analyze_text(self, text):
        c = len(text)
        return (c, str(c), f"Characters: {c}")
