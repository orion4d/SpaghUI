# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
from nodes.secret_orion_qr_generator.implementation import AZTEC_AVAILABLE, AztecCode, Image, pil2tensor


class OrionAztecGenerator:
    
    def generate_aztec(self, text, size, border):
        if not AZTEC_AVAILABLE: 
            raise ImportError("Librairie 'aztec-code-generator' manquante.")
        
        try:
            # Génération avec l'ancienne librairie
            aztec = AztecCode(text)
            
            # Cette méthode plantait avant le patch "Image.ANTIALIAS"
            # module_size=1 pour avoir la base brute
            img = aztec.image(module_size=1, border=border)
            
            # Conversion en RGB
            img = img.convert("RGB")
            
            # Redimensionnement propre (Nearest) pour la taille demandée
            img = img.resize((size, size), resample=Image.NEAREST)
            
            return (pil2tensor(img),)
            
        except Exception as e:
            # Affiche l'erreur si le patch ne suffit pas
            raise RuntimeError(f"Erreur Aztec: {str(e)}")
