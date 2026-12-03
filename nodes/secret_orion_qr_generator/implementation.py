# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
import torch
import numpy as np
import io
from PIL import Image, ImageOps

# ==============================================================================
# 🩹 MONKEY PATCH PILLOW (CRUCIAL POUR AZTEC)
# ==============================================================================
# La librairie 'aztec-code-generator' est vieille et utilise 'Image.ANTIALIAS'
# qui n'existe plus dans Pillow 10+. On le réinjecte de force ici.
if not hasattr(Image, "ANTIALIAS"):
    Image.ANTIALIAS = Image.Resampling.LANCZOS
    Image.NEAREST = Image.Resampling.NEAREST

# ==============================================================================
# GESTION DES DÉPENDANCES
# ==============================================================================
SEGNO_AVAILABLE = False
AZTEC_AVAILABLE = False
ZXING_AVAILABLE = False

try:
    import segno
    SEGNO_AVAILABLE = True
except ImportError: pass

try:
    from aztec_code_generator import AztecCode
    AZTEC_AVAILABLE = True
except ImportError: pass

try:
    import zxingcpp
    ZXING_AVAILABLE = True
except ImportError: pass

def pil2tensor(image):
    return torch.from_numpy(np.array(image).astype(np.float32) / 255.0).unsqueeze(0)

# ==============================================================================
# 1. STANDARD QR GENERATOR (Via Segno - Top Qualité)
# ==============================================================================
class OrionQRGenerator:
    
    def generate_qr(self, text, qr_type, error_correction, border, force_size, dark_color, light_color):
        if not SEGNO_AVAILABLE: 
            raise ImportError("Librairie 'segno' manquante. (pip install segno pypng)")
        
        ec_map = {"L (7%)": "L", "M (15%)": "M", "Q (25%)": "Q", "H (30%)": "H"}
        ec = ec_map.get(error_correction, "H")
        
        micro = (qr_type == "Micro QR (Auto)")
        version = None
        if qr_type == "Version 1 (Old)": version = 1
        elif qr_type == "Version 40 (Huge)": version = 40
        
        try: 
            qr = segno.make(text, error=ec, version=version, micro=micro)
        except Exception as e:
            print(f"QR Fallback: {e}")
            qr = segno.make(text, error=ec)
        
        buffer = io.BytesIO()
        try:
            qr.save(buffer, kind='png', scale=1, border=border, dark=dark_color, light=light_color)
        except Exception as e:
             raise RuntimeError(f"Erreur Segno Save: {e}. (Installez pypng)")

        buffer.seek(0)
        pil_qr = Image.open(buffer).convert("RGB")
        
        # Resize Pixel Perfect
        if force_size > 0: 
            pil_qr = pil_qr.resize((force_size, force_size), resample=Image.NEAREST)
        else:
            w, h = pil_qr.size
            pil_qr = pil_qr.resize((w*10, h*10), resample=Image.NEAREST)
            
        return (pil2tensor(pil_qr),)

# ==============================================================================
# 2. AZTEC GENERATOR (Via aztec-code-generator + PATCH PILLOW)
# ==============================================================================

# ==============================================================================
# 3. UNIVERSAL READER
# ==============================================================================

# ==============================================================================
# 4. QR STATS
# ==============================================================================
