# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
class BinaryToCompactMorse:
    """
    Convertit une chaîne binaire (01010) en pseudo-Morse compact.
    0 devient '.'
    1 devient '-'
    """
    
    
    def convert(self, binary_text):
        # On nettoie l'entrée pour ne garder que 0, 1 et espace
        compact_morse = ""
        for char in binary_text:
            if char == '0':
                compact_morse += "."
            elif char == '1':
                compact_morse += "-"
            elif char == ' ':
                compact_morse += " / " # Séparateur d'octet
            elif char == '\n':
                compact_morse += " / "
        
        return (compact_morse.strip(),)
