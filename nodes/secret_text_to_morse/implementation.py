# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
import torch
import numpy as np
import unicodedata

# --- Dictionnaire Morse International Étendu (V4) ---
MORSE_CODE_DICT = {
    'A': '.-', 'B': '-...', 'C': '-.-.', 'D': '-..', 'E': '.', 'F': '..-.',
    'G': '--.', 'H': '....', 'I': '..', 'J': '.---', 'K': '-.-', 'L': '.-..',
    'M': '--', 'N': '-.', 'O': '---', 'P': '.--.', 'Q': '--.-', 'R': '.-.',
    'S': '...', 'T': '-', 'U': '..-', 'V': '...-', 'W': '.--', 'X': '-..-',
    'Y': '-.--', 'Z': '--..',
    '1': '.----', '2': '..---', '3': '...--', '4': '....-', '5': '.....',
    '6': '-....', '7': '--...', '8': '---..', '9': '----.', '0': '-----',
    'À': '.--.-', 'Å': '.--.-', 'Ä': '.-.-', 'Æ': '.-.-', 'Ç': '-.-..',
    'É': '..-..', 'È': '.-..-', 'Ê': '-..-', 'Ö': '---.', 'Ü': '..--',
    '.': '.-.-.-', ',': '--..--', '?': '..--..', "'": '.----.', '!': '-.-.--',
    '/': '-..-.', '(': '-.--.', ')': '-.--.-', '&': '.-...', ':': '---...',
    ';': '-.-.-.', '=': '-...-', '+': '.-.-.', '-': '-....-', '_': '..--.-',
    '"': '.-..-.', '$': '...-..-', '@': '.--.-.', ' ': '/'
}

REVERSE_MORSE_DICT = {v: k for k, v in MORSE_CODE_DICT.items()}

def remove_accents(input_str):
    nfkd_form = unicodedata.normalize('NFKD', input_str)
    return "".join([c for c in nfkd_form if not unicodedata.combining(c)])

class TextToMorse:
    
    def encode(self, text, compact_binary_mode):
        if compact_binary_mode:
            morse_output = ""
            for char in text:
                if char == '0': morse_output += "."
                elif char == '1': morse_output += "-"
                elif char == ' ' or char == '\n': morse_output += " / "
            return (morse_output.strip(),)

        clean_text = text.upper()
        morse_list = []
        for char in clean_text:
            if char in MORSE_CODE_DICT:
                morse_list.append(MORSE_CODE_DICT[char])
            elif char == ' ':
                morse_list.append('/') 
            elif char == '\n':
                morse_list.append('/')
            else:
                normalized = unicodedata.normalize('NFKD', char).encode('ASCII', 'ignore').decode('utf-8')
                if normalized in MORSE_CODE_DICT:
                    morse_list.append(MORSE_CODE_DICT[normalized])
        
        return (" ".join(morse_list),)
