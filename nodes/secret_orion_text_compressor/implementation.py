# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
import base64
import zlib
import lzma
import sys
from media_files import decode_base64, decompress

class OrionTextCompressor:
    """
    Compresse du texte pour réduire sa taille (idéal avant QR Code ou Modem).
    Sortie : Chaîne Base64 représentant les données compressées.
    Supporte ZLIB (Standard) et LZMA (Haute compression type 7zip).
    """
    


    def compress_text(self, text, method, level):
        # 1. Conversion Texte -> Bytes
        original_bytes = text.encode('utf-8')
        orig_len = len(original_bytes)
        
        compressed_bytes = None
        algo_name = ""

        # 2. Compression
        try:
            if "ZLIB" in method:
                algo_name = "zlib"
                # zlib.compress(data, level)
                compressed_bytes = zlib.compress(original_bytes, level=level)
            else:
                algo_name = "lzma"
                # LZMA preset
                compressed_bytes = lzma.compress(original_bytes, preset=level)
        except Exception as e:
            return ("", f"Erreur Compression: {e}")

        # 3. Encodage Base64 (Pour transport Orion4D)
        b64_output = base64.b64encode(compressed_bytes).decode('utf-8')
        
        # 4. Stats
        comp_len = len(b64_output) # On mesure la taille du B64 final car c'est ce qu'on transmet
        ratio = (1 - (comp_len / orig_len)) * 100 if orig_len > 0 else 0
        
        stats = f"""--- COMPRESSION REPORT ({algo_name}) ---
Original: {orig_len} bytes
Final (Base64): {comp_len} characters
Savings: {ratio:.2f}%
"""
        # Si le fichier est plus gros après (ça arrive sur les textes très courts), on prévient
        if comp_len > orig_len:
            stats += "\n⚠️ This text is too short to benefit from compression. The result is larger than the input."
            
        return (b64_output, stats)
