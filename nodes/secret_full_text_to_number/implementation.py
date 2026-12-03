# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.


class FullTextToNumber:
    """
    Convertit du texte vers nombre.
    - Fix V5 : Support correct des mots finissant par 's' (Trois, Millions, Cents).
    """
    


    def convert_back_to_number(self, full_text, language):
        # 0. Dictionnaires Étendus (Pluriels inclus)
        if language == "Français":
            word_map = {
                'zero': 0, 'zéro': 0, 'un': 1, 'une': 1, 'deux': 2, 'trois': 3, 'quatre': 4, 'cinq': 5,
                'six': 6, 'sept': 7, 'huit': 8, 'neuf': 9, 'dix': 10, 'onze': 11, 'douze': 12,
                'treize': 13, 'quatorze': 14, 'quinze': 15, 'seize': 16,
                'vingt': 20, 'trente': 30, 'quarante': 40, 'cinquante': 50, 'soixante': 60,
                'soixante-dix': 70, 
                'quatre-vingt': 80, 'quatre-vingts': 80, # Singulier et Pluriel
                'quatre-vingt-dix': 90,
            }
            # Multiplicateurs avec pluriels
            multipliers = {
                'cent': 100, 'cents': 100, 
                'mille': 1000, 
                'million': 1000000, 'millions': 1000000,
                'milliard': 1000000000, 'milliards': 1000000000
            }
            separators = ['virgule', 'point']
        else:
            word_map = {
                'zero': 0, 'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5,
                'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10, 'eleven': 11,
                'twelve': 12, 'thirteen': 13, 'fourteen': 14, 'fifteen': 15, 'sixteen': 16,
                'seventeen': 17, 'eighteen': 18, 'nineteen': 19,
                'twenty': 20, 'thirty': 30, 'forty': 40, 'fifty': 50, 'sixty': 60,
                'seventy': 70, 'eighty': 80, 'ninety': 90
            }
            multipliers = {
                'hundred': 100, 'thousand': 1000, 
                'million': 1000000, 'millions': 1000000,
                'billion': 1000000000, 'billions': 1000000000
            }
            separators = ['point', 'dot']

        # 1. Nettoyage Doux (Ne supprime plus les 's' finaux aveuglément)
        clean_txt = full_text.lower().replace("-", " ") 
        
        # 2. Séparation Entier / Décimal
        integer_part_words = []
        decimal_part_words = []
        is_decimal = False
        
        tokens = clean_txt.split()
        
        for token in tokens:
            if token in separators:
                is_decimal = True
                continue
            
            # Gestion basique des pluriels non gérés par le dict (ex: typo "milless")
            # Mais "trois" ne sera pas touché car il est dans le dict
            
            if is_decimal:
                decimal_part_words.append(token)
            else:
                integer_part_words.append(token)

        try:
            # 3. Parsing Partie Entière
            final_int = 0
            current_chunk = 0
            
            for word in integer_part_words:
                if word in word_map:
                    current_chunk += word_map[word]
                
                elif word in multipliers:
                    mult = multipliers[word]
                    
                    if mult == 100: # Cent / Hundred
                        current_chunk = (current_chunk if current_chunk > 0 else 1) * 100
                    
                    elif mult >= 1000: # Mille / Million
                        to_add = (current_chunk if current_chunk > 0 else 1) * mult
                        final_int += to_add
                        current_chunk = 0
                
                elif word == "et": continue 
                else:
                    return ("", f"❌ Erreur : Mot inconnu '{word}'")

            final_int += current_chunk 

            # 4. Parsing Partie Décimale
            final_dec_str = ""
            if decimal_part_words:
                for word in decimal_part_words:
                    if word in word_map and word_map[word] < 10:
                        final_dec_str += str(word_map[word])
                    else:
                        if word in word_map: final_dec_str += str(word_map[word])
                        else: return ("", f"❌ Decimal error: invalid word '{word}'")
            
            result_str = str(final_int)
            if final_dec_str:
                result_str += "." + final_dec_str
            
            return (result_str, "✅ Success")

        except Exception as e:
            return ("", f"❌ Exception critique : {str(e)}")
