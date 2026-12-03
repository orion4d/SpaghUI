# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
from nodes.secret_orion_stego_embed.implementation import tensor2rgb_u8


class OrionStegoCapacity:
    
    def calc(self, image):
        img = tensor2rgb_u8(image)
        h, w, _ = img.shape
        us_bpc1 = max(0, ((h * w * 3 * 1) // 8) - 65)
        us_bpc2 = max(0, ((h * w * 3 * 2) // 8) - 65)
        return (f"📊 Capacity ({w}x{h}):\n• Mode Fast: {us_bpc1/1024:.2f} KB\n• Mode High: {us_bpc2/1024:.2f} KB",)
