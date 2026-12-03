# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
import torch

class TextToMilitaryAlphabet:
    """
    V2 : Encodeur.
    Convertit du texte vers l'Alphabet Phonétique (OTAN/FR).
    """
    


    def convert_to_military(self, text, alphabet, word_separator, space_replacement):
        
        # --- FRANÇAIS ---
        french_map = {
            'A': 'Anatole', 'B': 'Berthe', 'C': 'Célestine', 'D': 'Désiré', 'E': 'Eugène',
            'F': 'François', 'G': 'Gaston', 'H': 'Henri', 'I': 'Irma', 'J': 'Joseph',
            'K': 'Kléber', 'L': 'Louis', 'M': 'Marcel', 'N': 'Nicolas', 'O': 'Oscar',
            'P': 'Pierre', 'Q': 'Quintal', 'R': 'Raoul', 'S': 'Suzanne', 'T': 'Thérèse',
            'U': 'Ursule', 'V': 'Victor', 'W': 'William', 'X': 'Xavier', 'Y': 'Yvonne', 'Z': 'Zoé',
            '0': 'Zéro', '1': 'Un', '2': 'Deux', '3': 'Trois', '4': 'Quatre',
            '5': 'Cinq', '6': 'Six', '7': 'Sept', '8': 'Huit', '9': 'Neuf',
            '.': 'Point', ',': 'Virgule', '?': 'Interrogation', '!': 'Exclamation'
        }

        # --- OTAN ---
        nato_map = {
            'A': 'Alpha', 'B': 'Bravo', 'C': 'Charlie', 'D': 'Delta', 'E': 'Echo',
            'F': 'Foxtrot', 'G': 'Golf', 'H': 'Hotel', 'I': 'India', 'J': 'Juliett',
            'K': 'Kilo', 'L': 'Lima', 'M': 'Mike', 'N': 'November', 'O': 'Oscar',
            'P': 'Papa', 'Q': 'Quebec', 'R': 'Romeo', 'S': 'Sierra', 'T': 'Tango',
            'U': 'Uniform', 'V': 'Victor', 'W': 'Whiskey', 'X': 'X-ray', 'Y': 'Yankee', 'Z': 'Zulu',
            '0': 'Zero', '1': 'One', '2': 'Two', '3': 'Three', '4': 'Four',
            '5': 'Five', '6': 'Six', '7': 'Seven', '8': 'Eight', '9': 'Nine',
            ',': 'Decimal', '.': 'Stop', '00': 'Hundred', '000': 'Thousand'
        }

        processed_text = text.upper()
        current_map = nato_map if "NATO" in alphabet else french_map
        
        if "NATO" in alphabet:
            processed_text = processed_text.replace("000", "§").replace("00", "µ")
            current_map['§'] = 'Thousand'
            current_map['µ'] = 'Hundred'

        result_list = []
        
        # Tokenization
        for char in processed_text:
            if char in current_map:
                result_list.append(current_map[char])
            elif char in [" ", "\n", "\t"]:
                # Gestion intelligente des espaces multiples
                if result_list and result_list[-1] != space_replacement: 
                     result_list.append(space_replacement)
            else:
                result_list.append(char)

        # Reconstruction intelligente
        final_string = ""
        for i, item in enumerate(result_list):
            if item == space_replacement:
                final_string += item # On n'ajoute pas de tiret avant/après le pipe
            else:
                final_string += item
                # On ajoute le séparateur de mot SEULEMENT si la suite n'est pas un espace
                if i < len(result_list) - 1:
                    if result_list[i+1] != space_replacement:
                        final_string += word_separator

        return (final_string,)
