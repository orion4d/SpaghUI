# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
from nodes.secret_stegano_hide.implementation import np


class SteganoReveal:

    def reveal_text(self, image):
        try:
            img_tensor = image[0]
            i = 255. * img_tensor.cpu().numpy()
            img_array = np.rint(np.clip(i, 0, 255)).astype(np.uint8)
            flat_img = img_array.flatten()
            lsb_array = flat_img & 1
            
            length_bits = "".join(map(str, lsb_array[:32]))
            message_length = int(length_bits, 2)
            
            if message_length * 8 > len(flat_img) - 32 or message_length < 0:
                 return ("No valid message.",)
            
            message_bits = lsb_array[32:32 + (message_length * 8)]
            return (np.packbits(message_bits).tobytes().decode("utf-8"),)
        except Exception as e:
            return (f"Erreur: {str(e)}",)
