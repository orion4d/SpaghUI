# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
import struct

from nodes.secret_orion_super_stego_embed.implementation import bytes_to_tensor, extract_bits, torch, unpack_payload


class OrionSuperStegoExtract:


    def execute(self, stego_image, passphrase):
        empty_img = torch.zeros((1, 64, 64, 3))
        outs = [""] * 10 + [empty_img] * 4
        
        for bpc in (2, 1):
            try:
                decrypted_data = extract_bits(stego_image, passphrase, bpc=bpc)
                break
            except (ValueError, struct.error):
                continue
        else:
            return tuple(outs + ["❌ Incorrect password or corrupt data."])

        try:
            texts, imgs_bytes = unpack_payload(decrypted_data)
        except (ValueError, struct.error):
            return tuple(outs + ["❌ Invalid or incomplete vault contents."])

        decoded_images = []
        for i, data in enumerate(imgs_bytes[:4]):
            if data is not None:
                try:
                    image = bytes_to_tensor(data)
                except ValueError:
                    return tuple(outs + [f"❌ Unreadable or oversized image {i + 1}."])
                decoded_images.append((i, image))
        for i, image in decoded_images:
            outs[10 + i] = image
        for i, text in enumerate(texts[:10]):
            outs[i] = text
        return tuple(outs + ["✅ Vault ouvert."])
