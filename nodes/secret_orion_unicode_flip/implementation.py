# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
import random

class OrionUnicodeFlip:
    """
    Transforme le texte de différentes manières.
    - Modes STRICTS (Reversibles) : Pour la stéganographie (Alien, Leet Strict).
    - Modes ARTISTIQUES (Irréversibles) : Pour le style (Leet Art, Random Case).
    """
    def __init__(self):
        # --- 1. UPSIDE DOWN ---
        self.FLIP_DICT = {
            'a': 'ɐ', 'b': 'q', 'c': 'ɔ', 'd': 'p', 'e': 'ǝ', 'f': 'ɟ', 'g': 'ɓ', 'h': 'ɥ', 'i': 'ᴉ', 'j': 'ɾ', 'k': 'ʞ', 'l': 'l', 'm': 'ɯ', 'n': 'u', 'o': 'o', 'p': 'd', 'q': 'b', 'r': 'ɹ', 's': 's', 't': 'ʇ', 'u': 'n', 'v': 'ʌ', 'w': 'ʍ', 'x': 'x', 'y': 'ʎ', 'z': 'z',
            'A': '∀', 'B': '𐐒', 'C': 'Ɔ', 'D': 'ᗡ', 'E': 'Ǝ', 'F': 'Ⅎ', 'G': '⅁', 'H': 'H', 'I': 'I', 'J': 'ſ', 'K': 'Ʞ', 'L': '˥', 'M': 'W', 'N': 'N', 'O': 'O', 'P': 'Ԁ', 'Q': 'Q', 'R': 'ᴚ', 'S': 'S', 'T': '⊥', 'U': '∩', 'V': 'Λ', 'W': 'M', 'X': 'X', 'Y': '⅄', 'Z': 'Z',
            '0': '0', '1': 'Ɩ', '2': 'ᄅ', '3': 'Ɛ', '4': 'ㄣ', '5': 'ϛ', '6': '9', '7': 'ㄥ', '8': '8', '9': '6', '.': '˙', ',': "'", '?': '¿', '!': '¡', '"': '„', "'": ',', '(': ')', ')': '(', '[': ']', ']': '[', '{': '}', '}': '{', '<': '>', '>': '<', '_': '‾', '&': '⅋'
        }
        self.UNFLIP_DICT = {v: k for k, v in self.FLIP_DICT.items()}

        # --- 2. LEET SPEAK STRICT (Reversible) ---
        # Différencie Maj/Min pour permettre un décodage parfait.
        self.LEET_DICT_STRICT = {
            'a': '4', 'b': '8', 'c': '(', 'e': '3', 'g': '6', 'h': '#', 'i': '!', 
            'l': '1', 'o': '0', 's': '5', 't': '7', 'z': '2',
            'A': '@', 'B': 'ß', 'C': '[', 'E': '€', 'G': '9', 'H': 'H', 'I': '|', 
            'L': '£', 'O': 'Ø', 'S': '$', 'T': '+', 'Z': '%'
        }
        self.UNLEET_DICT_STRICT = {v: k for k, v in self.LEET_DICT_STRICT.items()}

        # --- 3. LEET SPEAK ARTISTIQUE (Irréversible / Style) ---
        # Le style classique, plus lisible mais ambigu (L = 1, I = 1).
        self.LEET_DICT_ARTIST = {
            'a': '4', 'A': '4', 'b': '8', 'B': '8', 'e': '3', 'E': '3',
            'g': '6', 'G': '6', 'i': '1', 'I': '1', 'l': '1', 'L': '1', 
            'o': '0', 'O': '0', 's': '5', 'S': '5', 't': '7', 'T': '7', 
            'z': '2', 'Z': '2'
        }

        # --- 4. ALIEN CIPHER (Reversible) ---
        self.CIPHER_DICT = {
            'a': 'α', 'b': 'β', 'c': 'ς', 'd': 'δ', 'e': 'ε', 'f': 'φ', 'g': 'γ', 'h': 'η', 'i': 'ι', 'j': 'ξ', 'k': 'κ', 'l': 'λ', 'm': 'μ', 'n': 'ν', 'o': 'ο', 'p': 'π', 'q': 'θ', 'r': 'ρ', 's': 'σ', 't': 'τ', 'u': 'υ', 'v': 'ʋ', 'w': 'ω', 'x': 'χ', 'y': 'ψ', 'z': 'ζ',
            'A': 'Δ', 'B': 'ß', 'C': '©', 'D': 'Ð', 'E': '€', 'F': 'ƒ', 'G': 'G', 'H': 'H', 'I': '∫', 'J': 'J', 'K': 'K', 'L': '£', 'M': 'M', 'N': 'N', 'O': 'Ø', 'P': 'P', 'Q': 'Q', 'R': '®', 'S': '$', 'T': '†', 'U': 'U', 'V': 'V', 'W': 'W', 'X': 'X', 'Y': '¥', 'Z': 'Z',
            ' ': '░' 
        }
        self.UNCIPHER_DICT = {v: k for k, v in self.CIPHER_DICT.items()}



    def process_text(self, text, operation):
        if not text:
            return ("",)

        final_text = text

        # --- REVERSIBLE ---
        if operation == "Alien Cipher (Encode)":
            result_chars = [self.CIPHER_DICT.get(char, char) for char in text]
            final_text = "".join(result_chars)
        elif operation == "Alien Cipher (Decode)":
            result_chars = [self.UNCIPHER_DICT.get(char, char) for char in text]
            final_text = "".join(result_chars)

        elif operation == "Leet Speak Strict (Encode)":
            result_chars = [self.LEET_DICT_STRICT.get(char, char) for char in text]
            final_text = "".join(result_chars)
        elif operation == "Leet Speak Strict (Decode)":
            result_chars = [self.UNLEET_DICT_STRICT.get(char, char) for char in text]
            final_text = "".join(result_chars)

        elif operation == "Upside Down (Flip)":
            reversed_text = text[::-1]
            result_chars = [self.FLIP_DICT.get(char, char) for char in reversed_text]
            final_text = "".join(result_chars)
        elif operation == "Upside Down (Restore)":
            restored_chars = [self.UNFLIP_DICT.get(char, char) for char in text]
            mapped_text = "".join(restored_chars)
            final_text = mapped_text[::-1]

        # --- ARTISTIQUE / IRREVERSIBLE ---
        elif operation == "Leet Speak Artistique (Classic 1337)":
            # Mapping simple, pas de restoration possible parfaite
            result_chars = [self.LEET_DICT_ARTIST.get(char, char) for char in text]
            final_text = "".join(result_chars)

        elif operation == "Random Case (Chaotic)":
            # Mélange aléatoire majuscules/minuscules
            char_list = []
            for char in text:
                if random.choice([True, False]):
                    char_list.append(char.upper())
                else:
                    char_list.append(char.lower())
            final_text = "".join(char_list)

        elif operation == "Reverse Text (Miroir)":
            final_text = text[::-1]

        return (final_text,)
