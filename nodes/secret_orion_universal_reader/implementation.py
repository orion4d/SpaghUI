# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
from nodes.secret_orion_qr_generator.implementation import Image, ZXING_AVAILABLE, np, zxingcpp


class OrionUniversalReader:
    
    def decode_barcode(self, image):
        if not ZXING_AVAILABLE: return ("Erreur: zxingcpp manquant", "Error")
        img_np = (image[0].cpu().numpy() * 255).astype(np.uint8)
        
        if img_np.shape[2] == 3: pil_img = Image.fromarray(img_np).convert("L")
        else: pil_img = Image.fromarray(img_np[:,:,0]).convert("L")
            
        results = zxingcpp.read_barcodes(pil_img)
        if not results: return ("No Code Detected", "None")
        return (results[0].text, str(results[0].format))
