# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
import numpy as np
import torch

class SteganoHide:

    def hide_text(self, image, text):
        img_tensor = image[0] 
        i = 255. * img_tensor.cpu().numpy()
        img_array = np.rint(np.clip(i, 0, 255)).astype(np.uint8)
        height, width, channels = img_array.shape
        
        text_bytes = text.encode('utf-8')
        message_length = len(text_bytes)
        required_bits = 32 + (message_length * 8)
        
        if required_bits > height * width * channels:
            raise ValueError("The text exceeds the image capacity.")

        payload = message_length.to_bytes(4, "big") + text_bytes
        flat_img = img_array.flatten()
        bits_array = np.unpackbits(np.frombuffer(payload, dtype=np.uint8))
        flat_img[:len(bits_array)] = (flat_img[:len(bits_array)] & 254) | bits_array
        
        stegano_array = flat_img.reshape((height, width, channels))
        stegano_tensor = torch.from_numpy(stegano_array.astype(np.float32) / 255.0).unsqueeze(0)
        return (stegano_tensor,)
