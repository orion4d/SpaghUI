# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.


class CompactMorseToBinary:
    """
    L'inverse : Retrouve le binaire depuis le pseudo-Morse.
    '.' devient 0
    '-' devient 1
    """
    
    
    def convert(self, morse_code):
        binary_out = ""
        
        # Nettoyage des séparateurs larges générés par l'audio
        clean_code = morse_code.replace(' / ', ' ')
        clean_code = clean_code.replace('/', ' ')
        
        for char in clean_code:
            if char == '.':
                binary_out += "0"
            elif char == '-' or char == '_': # Tolérance pour le décodage audio
                binary_out += "1"
            elif char == ' ':
                binary_out += " "
        
        return (binary_out.strip(),)
