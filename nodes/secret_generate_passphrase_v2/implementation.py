# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
import os
import math
import string
import random
import secrets  # Pour le "Vrai" aléatoire
from typing import List

# --- Constantes ---
AMBIGUOUS = set("Il1O0oB8S5Z2")
SYMBOLS_DEFAULT = "!@#$%^&*()_-+=[]{};:,.?/\\|~`"
CATEGORY = "Orion4D_SecretAgent/Encryption"

class GeneratePassphraseV2:
    """
    Générateur de Passphrase V2 (Universel).
    
    Modes de génération :
    1. 'Deterministic (Seed + Salt)': Le résultat dépend strictement du Seed. 
       Même Seed = Même Mot de passe.
       
    2. 'True Random (Ignore Seed)': Utilise la cryptographie du système (secrets).
       Le mot de passe change À CHAQUE FOIS, même si le seed reste fixe.
    """



    # Cette méthode est CRUCIALE pour le mode "True Random"

    def generate(
        self, generation_method, seed, output_mode, context_salt,
        length, use_lowercase, use_uppercase, use_digits, use_symbols, exclude_ambiguous,
        diceware_wordlist_path, num_words, separator, extra_digits_suffix
    ):
        # 1. Choix du Moteur Aléatoire (RNG)
        if generation_method == "True Random (Ignore Seed)":
            # Random Total : Utilise le module 'secrets' (OS entropy)
            rng = secrets.SystemRandom()
            debug_msg = "Mode: True Random (Secure)"
        else:
            # Random Seed (Déterministe) : Utilise 'random' avec une graine fixe
            init_state = f"{seed}_{context_salt}"
            rng = random.Random(init_state)
            debug_msg = f"Mode: Deterministic | Seed: {seed} | Salt: {context_salt}"

        # 2. Logique Diceware
        if output_mode == "diceware":
            words = self._load_wordlist(diceware_wordlist_path)
            
            # Sélection des mots avec le RNG choisi
            picks = [rng.choice(words) for _ in range(num_words)]
            passphrase = separator.join(picks)
            
            # Suffixe numérique
            if extra_digits_suffix > 0:
                digits = "".join(str(rng.randint(0, 9)) for _ in range(extra_digits_suffix))
                passphrase += digits
                
            entropy = num_words * math.log2(len(words)) + extra_digits_suffix * math.log2(10)
            return (passphrase, entropy, debug_msg)

        # 3. Logique Random Chars
        else:
            charset = self._build_charset(use_lowercase, use_uppercase, use_digits, use_symbols, exclude_ambiguous)
            
            # Génération caractère par caractère avec le RNG choisi
            passphrase = "".join(rng.choice(charset) for _ in range(length))
            
            # Suffixe numérique
            if extra_digits_suffix > 0:
                digits = "".join(str(rng.randint(0, 9)) for _ in range(extra_digits_suffix))
                passphrase += digits
                
            entropy = length * math.log2(len(charset)) + extra_digits_suffix * math.log2(10)
            return (passphrase, entropy, debug_msg)

    # --- Utilitaires ---

    def _build_charset(self, lower, upper, digits, symbols, no_ambig):
        pool = ""
        if lower: pool += string.ascii_lowercase
        if upper: pool += string.ascii_uppercase
        if digits: pool += string.digits
        if symbols: pool += SYMBOLS_DEFAULT
        
        if no_ambig:
            pool = "".join([c for c in pool if c not in AMBIGUOUS])
            
        if not pool: pool = string.ascii_lowercase 
        return list(pool)

    def _load_wordlist(self, path):
        if not path or not os.path.exists(path):
            raise ValueError("Import a word list to use Diceware.")
        with open(path, "r", encoding="utf-8-sig") as stream:
            words = list(dict.fromkeys(line.strip() for line in stream if line.strip()))
        if len(words) < 2:
            raise ValueError("The list must contain multiple distinct words.")
        return words
