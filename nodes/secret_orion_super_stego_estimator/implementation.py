# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
from nodes.secret_orion_super_stego_embed.implementation import pack_payload, tensor2rgb_u8


class OrionSuperStegoEstimator:

    
    

    def estimate(self, cover_image, mode, hidden_img_format, jpeg_quality, **kwargs):
        cover_arr = tensor2rgb_u8(cover_image)
        c_h, c_w, _ = cover_arr.shape
        bpc = 1 if "1 bit" in mode else 2
        capacity_bytes = (c_h * c_w * 3 * bpc) // 8
        
        texts = [kwargs.get(f"text_{i}", "") for i in range(1, 11)]
        images = [kwargs.get(f"image_{i}", None) for i in range(1, 5)]
        
        img_fmt = "PNG" if "PNG" in hidden_img_format else "JPEG"
        
        fits = False
        try:
            payload = pack_payload(texts, images, img_fmt, jpeg_quality)
            payload_size = len(payload) + 64 
            ratio = (payload_size / capacity_bytes) * 100
            
            report = f"📊 CAPACITY ESTIMATE\n"
            report += f"-----------------------\n"
            report += f"Cover: {c_w}x{c_h} px\n"
            report += f"Dispo: {capacity_bytes/1024:.2f} KB\n"
            report += f"Besoin: {payload_size/1024:.2f} KB\n"
            report += f"Occupation: {ratio:.1f}%\n"
            
            if payload_size < capacity_bytes:
                report += "✅ STATUS: OK"
                fits = True
            else:
                diff = payload_size - capacity_bytes
                report += f"❌ TROP GROS (Manque {diff/1024:.2f} KB)"
                fits = False
        except Exception as e:
            report = f"Erreur simulation: {e}"
            fits = False

        return (report, fits, cover_image) + tuple(texts) + tuple(images)
