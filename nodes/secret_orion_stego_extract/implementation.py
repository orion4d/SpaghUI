# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
from nodes.secret_orion_stego_embed.implementation import Image, _bits_to_bytes, _extract_bits, _parse_header, decrypt_data, io, np, rgb_u8_to_tensor, tensor2rgb_u8, torch


class OrionStegoExtract:


    def extract(self, stego_image, passphrase):
        img = tensor2rgb_u8(stego_image)
        header_len_bytes = 65
        found_header = None
        
        for bpc_try in [1, 2]:
            bits = _extract_bits(img, header_len_bytes * 8, bpc_try)
            res = _parse_header(_bits_to_bytes(bits))
            if res and res[0] == bpc_try:
                found_header = res
                break
        
        if not found_header: return (torch.zeros((1, 64, 64, 3)), "❌ Header not found. Check that the PNG is intact.")
            
        bpc, h, w, enc_type, salt, nonce, tag, length = found_header
        
        total_bits = (header_len_bytes + length) * 8
        all_bits = _extract_bits(img, total_bits, bpc)
        ciphertext = _bits_to_bytes(all_bits)[header_len_bytes : header_len_bytes+length]
        
        try:
            plaintext = decrypt_data(salt, nonce, tag, ciphertext, passphrase)
        except ValueError:
            return (torch.zeros((1, 64, 64, 3)), "❌ Incorrect password or corrupt data.")

        try:
            with Image.open(io.BytesIO(plaintext)) as image:
                pil_img = image.convert("RGB")
        except (OSError, Image.DecompressionBombError):
            return (torch.zeros((1, 64, 64, 3)), "❌ Image interne corrompue ou trop grande.")
        return rgb_u8_to_tensor(np.array(pil_img)) + (f"✅ Restored image at {w}x{h}.",)
