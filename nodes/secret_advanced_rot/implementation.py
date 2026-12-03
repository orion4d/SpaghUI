# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
import string

class AdvancedRot:
    
    def process(self, text, shift, mode):
        result = []
        
        # --- MODE 1 : Lettres seules ---
        if mode == "Lettres (A-Z) uniquement":
            for char in text:
                if char.isalpha():
                    # Gestion Majuscule/Minuscule
                    start = ord('A') if char.isupper() else ord('a')
                    # Formule magique du décalage avec modulo 26
                    new_char = chr((ord(char) - start + shift) % 26 + start)
                    result.append(new_char)
                else:
                    result.append(char) # On ne touche pas aux chiffres/symboles

        # --- MODE 2 : Lettres et Chiffres (séparés) ---
        elif mode == "Lettres & Chiffres (Indépendants)":
            for char in text:
                if char.isalpha():
                    start = ord('A') if char.isupper() else ord('a')
                    new_char = chr((ord(char) - start + shift) % 26 + start)
                    result.append(new_char)
                elif char.isdigit():
                    # Rotation des chiffres 0-9 (Modulo 10)
                    # ex: 9 + 1 devient 0
                    start = ord('0')
                    new_char = chr((ord(char) - start + shift) % 10 + start)
                    result.append(new_char)
                else:
                    result.append(char)

        # --- MODE 3 : Tout (ASCII étendu - Style ROT47) ---
        elif mode == "Tout (Mode ASCII/ROT47)":
            # On prend tous les caractères imprimables (de '!' à '~')
            # ASCII 33 à 126
            min_ascii = 33
            max_ascii = 126
            range_len = max_ascii - min_ascii + 1
            
            for char in text:
                val = ord(char)
                if min_ascii <= val <= max_ascii:
                    # Décalage sur toute la plage ASCII
                    new_char = chr((val - min_ascii + shift) % range_len + min_ascii)
                    result.append(new_char)
                else:
                    result.append(char) # Espaces et sauts de ligne restent

        return ("".join(result),)
