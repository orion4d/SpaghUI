# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
import torch
import numpy as np
import base64
from io import BytesIO
from PIL import Image

class ImageToBase64:


    def encode_image(self, image, format="PNG", quality=90):
        # L'image arrive sous forme de Tensor [Batch, Height, Width, Channels]
        # On ne prend que la première image du batch pour simplifier
        # (Orion4D gère les images en 0.0-1.0 float)
        
        # 1. Conversion Tensor -> Numpy -> PIL
        i = 255. * image[0].cpu().numpy()
        img = Image.fromarray(np.clip(i, 0, 255).astype(np.uint8))

        # 2. Sauvegarde en mémoire (BytesIO) au lieu d'un fichier
        buffered = BytesIO()
        if format == "JPEG":
            img.save(buffered, format="JPEG", quality=quality)
        else:
            img.save(buffered, format="PNG")
            
        # 3. Encodage en Base64
        img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
        
        return (img_str,)
