# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.


class MilitaryAlphabetToText:
    """
    V3 : Décodeur Miroir.
    Options identiques à l'encodeur pour une reconstruction parfaite.
    """


    def decode_military(self, phonetic_string, alphabet, word_separator, space_replacement):
        
        # Mappings Inverses
        french_map_inv = {
            'ANATOLE': 'A', 'BERTHE': 'B', 'CELESTINE': 'C', 'CÉLESTINE': 'C', 'DESIRE': 'D', 'DÉSIRÉ': 'D',
            'EUGENE': 'E', 'EUGÈNE': 'E', 'FRANCOIS': 'F', 'FRANÇOIS': 'F', 'GASTON': 'G', 'HENRI': 'H',
            'IRMA': 'I', 'JOSEPH': 'J', 'KLEBER': 'K', 'KLÉBER': 'K', 'LOUIS': 'L', 'MARCEL': 'M',
            'NICOLAS': 'N', 'OSCAR': 'O', 'PIERRE': 'P', 'QUINTAL': 'Q', 'RAOUL': 'R', 'SUZANNE': 'S',
            'THERESE': 'T', 'THÉRÈSE': 'T', 'URSULE': 'U', 'VICTOR': 'V', 'WILLIAM': 'W', 'XAVIER': 'X',
            'YVONNE': 'Y', 'ZOE': 'Z', 'ZOÉ': 'Z',
            'ZERO': '0', 'ZÉRO': '0', 'UN': '1', 'DEUX': '2', 'TROIS': '3', 'QUATRE': '4',
            'CINQ': '5', 'SIX': '6', 'SEPT': '7', 'HUIT': '8', 'NEUF': '9', 
            'POINT': '.', 'VIRGULE': ','
        }

        nato_map_inv = {
            'ALPHA': 'A', 'BRAVO': 'B', 'CHARLIE': 'C', 'DELTA': 'D', 'ECHO': 'E',
            'FOXTROT': 'F', 'GOLF': 'G', 'HOTEL': 'H', 'INDIA': 'I', 'JULIETT': 'J', 'JULIET': 'J',
            'KILO': 'K', 'LIMA': 'L', 'MIKE': 'M', 'NOVEMBER': 'N', 'OSCAR': 'O',
            'PAPA': 'P', 'QUEBEC': 'Q', 'ROMEO': 'R', 'SIERRA': 'S', 'TANGO': 'T',
            'UNIFORM': 'U', 'VICTOR': 'V', 'WHISKEY': 'W', 'X-RAY': 'X', 'XRAY': 'X',
            'YANKEE': 'Y', 'ZULU': 'Z',
            'ZERO': '0', 'ONE': '1', 'TWO': '2', 'THREE': '3', 'FOUR': '4',
            'FIVE': '5', 'SIX': '6', 'SEVEN': '7', 'EIGHT': '8', 'NINE': '9',
            'DECIMAL': ',', 'STOP': '.', 'HUNDRED': '00', 'THOUSAND': '000'
        }

        current_map = nato_map_inv if "NATO" in alphabet else french_map_inv
        
        # 1. SPLIT par "Remplacement d'Espace"
        # Exemple : "ALPHA-BRAVO | CHARLIE" -> ["ALPHA-BRAVO", "CHARLIE"]
        # Cela nous permet de séparer les mots originaux.
        raw_words = phonetic_string.split(space_replacement)
        
        decoded_message = []
        
        for raw_word in raw_words:
            # 2. SPLIT par "Séparateur de Mots"
            # Exemple : "ALPHA-BRAVO" -> ["ALPHA", "BRAVO"]
            # Si separator est vide, on prend tout le mot
            if word_separator:
                tokens = raw_word.split(word_separator)
            else:
                tokens = [raw_word] # Cas rare où pas de séparateur
            
            reconstructed_word = ""
            for token in tokens:
                t_clean = token.strip().upper()
                if not t_clean: continue
                
                if t_clean in current_map:
                    reconstructed_word += current_map[t_clean]
                else:
                    # Si inconnu, on le garde tel quel ou on l'ignore (ici on garde pour debug)
                    # reconstructed_word += "?" 
                    pass 
            
            decoded_message.append(reconstructed_word)
            
        # 3. REJOINDRE avec des espaces standards
        final_text = " ".join(decoded_message)

        return (final_text,)
