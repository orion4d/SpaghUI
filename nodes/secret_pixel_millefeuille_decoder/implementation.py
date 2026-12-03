# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
from nodes.secret_pixel_millefeuille_encoder.implementation import SYSTEM, torch, unpack_pixels_to_bits


class PixelMillefeuilleDecoder:


    def decode(self, image, decoding_mode):
        img_tensor = image[0] 
        # Safety RGBA check
        if img_tensor.shape[2] == 3:
            h, w, _ = img_tensor.shape
            alpha = torch.ones((h, w, 1), device=img_tensor.device)
            img_tensor = torch.cat((img_tensor, alpha), dim=2)
            
        final_tensor = img_tensor.unsqueeze(0)
        bit_streams, lengths = unpack_pixels_to_bits(final_tensor)
        
        if isinstance(lengths, str): # Error returned
            return ("", "", "", "", lengths)

        decoded = []
        for bits in bit_streams:
            if not bits:
                decoded.append("")
                continue
            
            if decoding_mode == "brut_ascii":
                chars = bytearray()
                n_bytes = len(bits)//8
                for i in range(n_bytes):
                    val = 0
                    for b in range(8): val = (val << 1) | bits[i*8 + b]
                    chars.append(val)
                decoded.append(chars.decode('utf-8', errors='ignore'))
            else:
                use_huff = (decoding_mode == "huffman")
                ids = SYSTEM.decode_bits(bits, use_huffman=use_huff)
                decoded.append(SYSTEM.detokenize(ids))
        
        return tuple(decoded) + (f"OK. Len: {lengths}",)
