# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
from nodes.secret_orion_text_to_image.implementation import Image, OCR_AVAILABLE, np, pytesseract, re


class OrionSimpleOCR:
    """
    Lecteur OCR V9.
    """


    def read_text(self, image, language, whitelist_mode, format_output):
        if not OCR_AVAILABLE: return ("❌ ERREUR: 'pytesseract' manquant.",)

        img_tensor = image[0]
        i_255 = 255. * img_tensor.cpu().numpy()
        pil_img = Image.fromarray(np.clip(i_255, 0, 255).astype(np.uint8))
        
        # Binarisation
        pil_img = pil_img.convert('L')
        pil_img = pil_img.point(lambda x: 0 if x < 140 else 255, '1')

        try:
            custom_config = r'--oem 3 --psm 6'
            if whitelist_mode == "Numeric Only (0-9)":
                custom_config += r' -c tessedit_char_whitelist=0123456789'
            
            text = pytesseract.image_to_string(pil_img, lang=language, config=custom_config)
            
            # Post-Processing Sauts de Ligne
            if format_output == "Merge Lines (Add Space)":
                # Idéal pour du texte humain: remplace \n par Espace
                text = text.replace('\n', ' ').replace('\r', ' ')
                text = re.sub(' +', ' ', text)
                
            elif format_output == "Merge Hash (No Space)":
                # Idéal pour Base64/Hex: colle tout
                text = text.replace('\n', '').replace('\r', '').replace(' ', '')

            return (text.strip(),)
            
        except Exception as e:
            # Fallback
            if "parameter" in str(e):
                text = pytesseract.image_to_string(pil_img, lang=language, config=r'--oem 3 --psm 6')
                return (text.strip(),)
            return (f"❌ Erreur: {e}",)
