# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
import unicodedata

class TextMorseNormalizer:
    """
    Nettoie et normalise le texte pour le rendre 100% compatible avec le code Morse.
    - Convertit en MAJUSCULES.
    - Garde les accents supportés (É, À, Ç...).
    - Simplifie les accents non supportés (Ô -> O, ê -> E).
    - Remplace les caractères inconnus par un placeholder.
    """
    
    # Liste des caractères supportés par notre nœud Morse V4/V5
    ALLOWED_CHARS = set([
        'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 
        'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
        '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
        'À', 'Å', 'Ä', 'Æ', 'Ç', 'É', 'È', 'Ê', 'Ö', 'Ü', # Accents Morse étendus
        '.', ',', '?', "'", '!', '/', '(', ')', '&', ':', ';', '=', '+', 
        '-', '_', '"', '$', '@', ' '
    ])

    

    def normalize(self, text, fallback_char, remove_extra_spaces):
        # 1. Majuscules
        text = text.upper()
        normalized_out = []
        
        for char in text:
            # 2. Gestion des sauts de ligne (deviennent des espaces)
            if char == '\n' or char == '\r':
                normalized_out.append(' ')
                continue

            # 3. Si le caractère est valide, on le garde
            if char in self.ALLOWED_CHARS:
                normalized_out.append(char)
                continue
            
            # 4. Tentative de simplification (Normalisation Unicode NFD)
            # Cela sépare le caractère de base de son accent (ex: Ô -> O + ^)
            nfd_form = unicodedata.normalize('NFD', char)
            base_char = nfd_form[0] # On prend la lettre de base
            
            if base_char in self.ALLOWED_CHARS:
                normalized_out.append(base_char)
            else:
                # 5. Caractère irrécupérable -> Fallback
                normalized_out.append(fallback_char)
        
        result = "".join(normalized_out)
        
        # 6. Nettoyage final des espaces
        if remove_extra_spaces:
            # " ".join(split()) supprime les espaces multiples et trims le début/fin
            result = " ".join(result.split())
            
        return (result,)
