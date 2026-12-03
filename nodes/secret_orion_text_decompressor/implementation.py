# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
from nodes.secret_orion_text_compressor.implementation import decode_base64, decompress, lzma, zlib


class OrionTextDecompressor:
    """
    Décompresse le texte (Format Base64 -> Binaire -> Texte).
    Détecte automatiquement si c'est du ZLIB ou LZMA si possible, 
    sinon utilise la méthode sélectionnée.
    """


    def decompress_text(self, compressed_b64, method):
        if not compressed_b64:
            return ("",)

        try:
            # 1. Décodage Base64
            # On nettoie les espaces/retours à la ligne éventuels
            compressed_bytes = decode_base64(compressed_b64)
            
            decompressed_bytes = None

            # 2. Décompression
            if method == "Auto-Detect":
                # On essaie LZMA d'abord (Header start usually with 0xFD 0x37 0x7A 0x58 0x5A 0x00)
                # ou ZLIB (Header varies, often 0x78)
                try:
                    decompressed_bytes = decompress(compressed_bytes, "lzma")
                except lzma.LZMAError:
                    try:
                        decompressed_bytes = decompress(compressed_bytes, "zlib")
                    except zlib.error:
                        return ("Could not detect the compression format.",)
            
            elif method == "LZMA":
                decompressed_bytes = decompress(compressed_bytes, "lzma")
            
            elif method == "ZLIB":
                decompressed_bytes = decompress(compressed_bytes, "zlib")

            # 3. Conversion Bytes -> String
            original_text = decompressed_bytes.decode('utf-8')
            return (original_text,)

        except Exception as e:
            return (f"❌ ERREUR DECOMPRESSION : {e}",)
