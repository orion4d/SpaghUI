# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
import os
import base64
import random
import secrets
import struct
import zlib
from media_files import decompress
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from argon2.low_level import hash_secret_raw, Type

DECIMAL_RADIX = 10**9
MAX_DECIMAL_DIGITS = 50_000


def to_decimal(data):
    if len(data) > 20_000:
        raise ValueError("Use Base64 to encrypt data of this size.")
    number = int.from_bytes(data, "big")
    blocks = []
    while number >= DECIMAL_RADIX:
        number, remainder = divmod(number, DECIMAL_RADIX)
        blocks.append(f"{remainder:09}")
    return str(number) + "".join(reversed(blocks))


def from_decimal(text):
    if not 1 <= len(text) <= MAX_DECIMAL_DIGITS or not text.isascii() or not text.isdecimal():
        raise ValueError("Invalid decimal format or input too long.")
    number = 0
    for start in range(0, len(text), 9):
        block = text[start:start + 9]
        number = number * 10**len(block) + int(block)
    return number.to_bytes((number.bit_length() + 7) // 8, "big")

class DecimalCipherV9:
    """
    Decimal Cipher V9.4 (Clean UI)
    - Action: Encrypt / Decrypt only.
    - Smart Convert: Handles the "Text -> ASCII Numbers" logic separately.
    - Security: Argon2id + ChaCha20-Poly1305 + Compression + Integer Fix.
    """



    # =========================
    # CRYPTO CORE (Inchangé)
    # =========================

    def _derive_key(self, passphrase: str, salt: bytes) -> bytes:
        return hash_secret_raw(
            secret=passphrase.encode(),
            salt=salt,
            time_cost=2,
            memory_cost=64 * 1024,
            parallelism=1,
            hash_len=32,
            type=Type.ID
        )

    def _encrypt(self, data: bytes, passphrase: str, rng: random.Random, do_compress: bool, fmt_decimal: bool) -> str:
        if do_compress:
            processed_data = zlib.compress(data, level=9)
            flag_byte = b'\x01'
        else:
            processed_data = data
            flag_byte = b'\x00'

        salt = bytes([secrets.randbelow(255) + 1]) + os.urandom(15) if fmt_decimal else os.urandom(16)
        nonce = os.urandom(12)
        key = self._derive_key(passphrase, salt)
        cipher = ChaCha20Poly1305(key)

        data_len = struct.pack('>I', len(processed_data))
        pad_size = rng.randint(16, 64)
        padding = os.urandom(pad_size)

        payload = flag_byte + data_len + processed_data + padding
        ciphertext = cipher.encrypt(nonce, payload, None)
        full_blob = salt + nonce + ciphertext

        if fmt_decimal:
            return "NUM|" + to_decimal(full_blob)
        else:
            return "DC9|" + base64.b64encode(full_blob).decode()

    def _decrypt(self, payload: str, passphrase: str) -> bytes:
        payload = payload.strip()
        try:
            if payload.startswith("NUM|"):
                raw = from_decimal(payload[4:])
            elif payload.startswith("DC9|"):
                raw = base64.b64decode(payload[4:])
            else:
                if payload.isdigit():
                    raw = from_decimal(payload)
                else:
                    raise ValueError("Format inconnu")
        except ValueError:
            raise ValueError("Invalid input format") from None

        if len(raw) < 16 + 12 + 16:
            raise ValueError("Incomplete input")

        try:
            salt = raw[:16]
            nonce = raw[16:28]
            ciphertext = raw[28:]
            key = self._derive_key(passphrase, salt)
            cipher = ChaCha20Poly1305(key)

            decrypted_block = cipher.decrypt(nonce, ciphertext, None)

            if len(decrypted_block) < 5:
                raise ValueError("Incomplete header")
            flag_byte = decrypted_block[0]
            real_len = struct.unpack('>I', decrypted_block[1:5])[0]
            if real_len > len(decrypted_block) - 5:
                raise ValueError("Incomplete payload")
            payload_data = decrypted_block[5 : 5 + real_len]

            if flag_byte == 1:
                return decompress(payload_data, "zlib")
            else:
                return payload_data
        except (InvalidTag, zlib.error, ValueError):
            raise ValueError("Decryption failed") from None

    # =========================
    # NODE LOGIC (Mise à jour pour UI Simplifiée)
    # =========================

    def process(self, text_or_decimal, passphrase, action, smart_convert, compress, output_fmt, seed):
        if not passphrase: return ("Erreur: Mot de passe requis",)
        rng = random.Random(seed)
        
        use_decimal_output = "Decimal Numbers" in output_fmt
        use_smart_convert = "Enabled" in smart_convert

        try:
            # --- ENCRYPT ---
            if action == "Encrypt":
                if use_smart_convert:
                    # Logique: Texte -> ASCII Numbers -> Encrypt
                    decimal_str = " ".join(str(ord(c)) for c in text_or_decimal)
                    data_bytes = decimal_str.encode("ascii")
                else:
                    # Logique: Raw
                    data_bytes = text_or_decimal.strip().encode("utf-8")

                return (self._encrypt(data_bytes, passphrase, rng, compress, use_decimal_output),)

            # --- DECRYPT ---
            else:
                decrypted_bytes = self._decrypt(text_or_decimal.strip(), passphrase)
                decrypted_text = decrypted_bytes.decode("utf-8")

        except (ValueError, zlib.error, struct.error):
            if action == "Encrypt":
                return ("ERREUR: Invalid or oversized input. Try Base64 for large data.",)
            return ("ERREUR: Invalid input, incorrect password or corrupt data.",)

        if not use_smart_convert:
            return (decrypted_text,)

        # Only convert a complete sequence. Never discard non-numeric words.
        tokens = decrypted_text.split()
        if not tokens or not all(token.isdecimal() for token in tokens):
            return (decrypted_text,)
        try:
            converted = "".join(chr(int(token)) for token in tokens)
            converted.encode("utf-8")  # Surrogates cannot be sent as UTF-8.
        except (ValueError, OverflowError):
            return (decrypted_text,)
        return (converted,)
