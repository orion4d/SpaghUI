# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
from nodes.secret_text_to_morse.implementation import REVERSE_MORSE_DICT


class MorseToText:
    
    def decode(self, morse_code, compact_binary_mode):
        if compact_binary_mode:
            binary_output = ""
            clean_code = morse_code.replace(' / ', ' ').replace('/', ' ')
            for char in clean_code:
                if char == '.': binary_output += "0"
                elif char == '-' or char == '_': binary_output += "1"
                elif char == ' ': binary_output += " "
            return (binary_output.strip(),)

        morse_code = morse_code.replace('_', '-') 
        clean_code = morse_code.replace(' / ', ' # ').replace('/', ' # ')
        words = clean_code.split('#')
        decoded_message = []
        for word in words:
            decoded_word = []
            chars = word.strip().split(' ')
            for char in chars:
                if char in REVERSE_MORSE_DICT:
                    decoded_word.append(REVERSE_MORSE_DICT[char])
            decoded_message.append("".join(decoded_word))
        return (" ".join(decoded_message),)
