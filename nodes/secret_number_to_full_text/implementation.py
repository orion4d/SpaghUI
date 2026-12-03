# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
import re

# ==============================================================================
# ENCODEUR : CHIFFRES -> LETTRES
# ==============================================================================
class NumberToFullText:
    """
    V3 : Convertit des chaînes de chiffres en toutes lettres.
    - Supporte jusqu'à 999 999 999.
    """
    


    def convert_text_numbers(self, text_input, language, mode):
        sanitized_chars = []
        for char in text_input:
            if char.isdigit() or char in [".", ",", " ", "\n"]:
                sanitized_chars.append(char)
            else:
                sanitized_chars.append("0")
        
        sanitized_text = "".join(sanitized_chars)
        tokens = sanitized_text.replace("\n", " ").split(" ")
        converted_tokens = []
        
        for token in tokens:
            if not token: continue
            clean_token = token.replace(",", ".")
            try:
                float(clean_token)
                text_ver = self._convert_single_number(clean_token, language, mode)
                converted_tokens.append(text_ver)
            except ValueError:
                pass

        return (" ".join(converted_tokens),)

    def _convert_single_number(self, str_num, language, mode):
        if "." in str_num:
            parts = str_num.split(".")
            integer_str = parts[0]
            decimal_str = parts[1]
        else:
            integer_str = str_num
            decimal_str = ""

        if not integer_str: integer_str = "0"
        n = int(integer_str)
        text_int = ""

        if mode == "Year (No 'Thousand')" and 1000 < n < 3000 and language == "English":
            century = n // 100
            year = n % 100
            text_int = f"{self._int_to_en(century)} {self._int_to_en(year)}"
        else:
            text_int = self._int_to_fr(n) if language == "Français" else self._int_to_en(n)

        if decimal_str:
            sep = " virgule " if language == "Français" else " point "
            fr_digits = ["zéro", "un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf"]
            en_digits = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
            target_map = fr_digits if language == "Français" else en_digits
            
            decimals_text_list = [target_map[int(d)] for d in decimal_str]
            text_dec = " ".join(decimals_text_list)
            return text_int + sep + text_dec
        else:
            return text_int

    def _int_to_fr(self, n):
        if n < 0: return "moins " + self._int_to_fr(-n)
        if n == 0: return "zéro"
        units = ["", "un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf"]
        teens = ["dix", "onze", "douze", "treize", "quatorze", "quinze", "seize", "dix-sept", "dix-huit", "dix-neuf"]
        tens = ["", "", "vingt", "trente", "quarante", "cinquante", "soixante", "soixante-dix", "quatre-vingts", "quatre-vingt-dix"]
        
        if n < 10: return units[n]
        if n < 20: return teens[n-10]
        if n < 100:
            t_digit = n // 10
            u_digit = n % 10
            if t_digit == 7: return f"soixante-{teens[u_digit] if u_digit < 10 else self._int_to_fr(10 + u_digit)}"
            if t_digit == 8: return f"quatre-vingts" if u_digit == 0 else f"quatre-vingt-{units[u_digit]}"
            if t_digit == 9: return f"quatre-vingt-{teens[u_digit] if u_digit < 10 else self._int_to_fr(10 + u_digit)}"
            base = tens[t_digit]
            return f"{base}-et-un" if u_digit == 1 else f"{base}-{units[u_digit]}" if u_digit > 0 else base
        if n < 1000:
            h = n // 100; r = n % 100
            base = "cent" if h == 1 else f"{units[h]} cents" if r == 0 else f"{units[h]} cent"
            return base if r == 0 else f"{base} {self._int_to_fr(r)}"
        if n < 1000000:
            t = n // 1000; r = n % 1000
            base = "mille" if t == 1 else f"{self._int_to_fr(t)} mille"
            return base if r == 0 else f"{base} {self._int_to_fr(r)}"
        if n < 1000000000:
            m = n // 1000000; r = n % 1000000
            base = "un million" if m == 1 else f"{self._int_to_fr(m)} millions"
            return base if r == 0 else f"{base} {self._int_to_fr(r)}"
        return str(n)

    def _int_to_en(self, n):
        if n < 0: return "minus " + self._int_to_en(-n)
        if n == 0: return "zero"
        units = ["", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", 
                 "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
        tens = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
        if n < 20: return units[n]
        if n < 100:
            t = n // 10; u = n % 10
            return tens[t] if u == 0 else f"{tens[t]}-{units[u]}"
        if n < 1000:
            h = n // 100; r = n % 100
            base = f"{units[h]} hundred"
            return base if r == 0 else f"{base} {self._int_to_en(r)}"
        if n < 1000000:
            t = n // 1000; r = n % 1000
            base = f"{self._int_to_en(t)} thousand"
            return base if r == 0 else f"{base} {self._int_to_en(r)}"
        if n < 1000000000:
            m = n // 1000000; r = n % 1000000
            base = f"{self._int_to_en(m)} million"
            return base if r == 0 else f"{base} {self._int_to_en(r)}"
        return str(n)


# ==============================================================================
# DECODEUR : LETTRES -> CHIFFRES (FIX V5: Pluriels & "Trois")
# ==============================================================================
