# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
from nodes.secret_orion_super_stego_embed.implementation import bytes_to_tensor, extract_bits, torch, unpack_payload


class OrionSuperStegoExtract:


    def execute(self, stego_image, passphrase):
        empty_img = torch.zeros((1, 64, 64, 3))
        outs = [""] * 10 + [empty_img] * 4
        
        try:
            decrypted_data = extract_bits(stego_image, passphrase, bpc=2)
        except Exception:
            try:
                decrypted_data = extract_bits(stego_image, passphrase, bpc=1)
            except Exception as e:
                return tuple(outs + [f"❌ Echec: {e}"])

        try:
            texts, imgs_bytes = unpack_payload(decrypted_data)
        except Exception as e:
            return tuple(outs + [f"❌ Data Corrupt: {e}"])

        final_texts = []
        for i in range(10): final_texts.append(texts[i] if i < len(texts) else "")
        final_imgs = []
        for i in range(4):
            if i < len(imgs_bytes) and imgs_bytes[i] is not None: final_imgs.append(bytes_to_tensor(imgs_bytes[i]))
            else: final_imgs.append(empty_img)
                
        return tuple(final_texts + final_imgs + ["✅ Vault ouvert."])
