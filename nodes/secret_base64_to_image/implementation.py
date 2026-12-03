# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
from nodes.secret_image_to_base64.implementation import BytesIO, Image, base64, np, torch


class Base64ToImage:


    def decode_image(self, base64_string):
        if not base64_string:
            # Retourne une image noire vide si pas de texte (évite le crash)
            return (torch.zeros((1, 64, 64, 3)),)

        try:
            # 1. Nettoyage du préfixe HTML si présent (ex: "data:image/png;base64,...")
            if "," in base64_string:
                base64_string = base64_string.split(",")[1]

            # 2. Décodage Base64 -> Bytes
            image_data = base64.b64decode(base64_string)
            
            # 3. Bytes -> PIL Image
            image = Image.open(BytesIO(image_data))
            
            # Conversion en RGB pour standardiser (enlève l'alpha si PNG transparent)
            image = image.convert("RGB")
            
            # 4. PIL -> Numpy -> Tensor
            image = np.array(image).astype(np.float32) / 255.0
            image = torch.from_numpy(image)[None,] # Ajout dimension Batch
            
            return (image,)
            
        except Exception as e:
            print(f"[Base64] Could not decode the image: {e}")
            return (torch.zeros((1, 64, 64, 3)),)
