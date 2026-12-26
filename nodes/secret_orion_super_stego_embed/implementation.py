# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
import io
import struct
import json
import numpy as np
import torch
from PIL import Image
from Crypto.Cipher import AES
from Crypto.Protocol.KDF import scrypt
from Crypto.Random import get_random_bytes
import media_files as folder_paths

# ==============================================================================
# CONFIG & CONSTANTS
# ==============================================================================
MAGIC_HEADER = b"ORION_SUPER_V1"
HEADER_LEN_SIZE = 4 

# ==============================================================================
# UTILITAIRES IMAGE
# ==============================================================================
def tensor2rgb_u8(img_tensor):
    if len(img_tensor.shape) == 4:
        img_tensor = img_tensor[0]
    t = img_tensor.detach().cpu().numpy()
    t = np.clip(t, 0.0, 1.0)
    arr = (t * 255.0).round().astype(np.uint8)
    if arr.ndim == 2: arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.shape[2] == 1: arr = np.tile(arr, (1, 1, 3))
    elif arr.shape[2] > 3: arr = arr[:, :, :3]
    return arr

def bytes_to_tensor(img_bytes):
    if img_bytes is None:
        return torch.zeros((1, 64, 64, 3))
    try:
        with Image.open(io.BytesIO(img_bytes)) as image:
            pil_img = image.convert("RGB")
    except (OSError, Image.DecompressionBombError):
        raise ValueError("Unreadable or oversized embedded image.") from None
    arr = np.array(pil_img).astype(np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


def tensor_to_bytes(image_tensor, fmt="JPEG", quality=85):
    if image_tensor is None: return None
    arr = tensor2rgb_u8(image_tensor)
    pil_img = Image.fromarray(arr)
    buf = io.BytesIO()
    if fmt == "PNG":
        pil_img.save(buf, format="PNG", compress_level=9)
    else:
        pil_img.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()

# ==============================================================================
# CRYPTO ENGINE
# ==============================================================================
def derive_key(passphrase: str, salt: bytes) -> bytes:
    return scrypt(passphrase.encode('utf-8'), salt, 32, N=2**14, r=8, p=1)

def encrypt_blob(data: bytes, passphrase: str) -> bytes:
    salt = get_random_bytes(16)
    nonce = get_random_bytes(12) 
    key = derive_key(passphrase, salt)
    cipher = AES.new(key, AES.MODE_GCM, nonce=nonce)
    ciphertext, tag = cipher.encrypt_and_digest(data)
    return salt + nonce + tag + ciphertext

def decrypt_blob(blob: bytes, passphrase: str) -> bytes:
    if len(blob) < 44: raise ValueError("Corrupt data (too short)")
    salt = blob[0:16]
    nonce = blob[16:28]
    tag = blob[28:44]
    ciphertext = blob[44:]
    key = derive_key(passphrase, salt)
    cipher = AES.new(key, AES.MODE_GCM, nonce=nonce)
    return cipher.decrypt_and_verify(ciphertext, tag)

# ==============================================================================
# PACKER ENGINE
# ==============================================================================
def pack_payload(texts, images, img_fmt, img_qual):
    metadata = {
        "txt_count": len(texts),
        "img_count": len(images),
        "img_sizes": [],
        "txt_sizes": []
    }
    binary_body = bytearray()
    
    for t in texts:
        t_bytes = t.encode('utf-8')
        metadata["txt_sizes"].append(len(t_bytes))
        binary_body.extend(t_bytes)
        
    for img in images:
        if img is not None:
            b_img = tensor_to_bytes(img, img_fmt, img_qual)
            metadata["img_sizes"].append(len(b_img))
            binary_body.extend(b_img)
        else:
            metadata["img_sizes"].append(0)

    json_header = json.dumps(metadata).encode('utf-8')
    header_len = len(json_header)
    return MAGIC_HEADER + struct.pack(">I", header_len) + json_header + binary_body

def unpack_payload(decrypted_data):
    ptr = 0
    if decrypted_data[ptr : ptr+len(MAGIC_HEADER)] != MAGIC_HEADER:
        raise ValueError("Invalid magic header")
    ptr += len(MAGIC_HEADER)
    
    header_len = struct.unpack(">I", decrypted_data[ptr : ptr+4])[0]
    ptr += 4
    
    json_bytes = decrypted_data[ptr : ptr+header_len]
    ptr += header_len
    metadata = json.loads(json_bytes.decode('utf-8'))
    
    if not isinstance(metadata, dict):
        raise ValueError("Invalid metadata")
    for field in ("txt_sizes", "img_sizes"):
        sizes = metadata.get(field)
        if not isinstance(sizes, list) or any(type(n) is not int or n < 0 for n in sizes):
            raise ValueError("Invalid payload sizes")
    if ptr + sum(metadata["txt_sizes"]) + sum(metadata["img_sizes"]) > len(decrypted_data):
        raise ValueError("Truncated payload")

    out_texts = []
    out_images = []
    
    for size in metadata["txt_sizes"]:
        txt_bytes = decrypted_data[ptr : ptr+size]
        out_texts.append(txt_bytes.decode('utf-8'))
        ptr += size
        
    for size in metadata["img_sizes"]:
        if size == 0:
            out_images.append(None)
        else:
            img_bytes = decrypted_data[ptr : ptr+size]
            out_images.append(img_bytes)
            ptr += size
            
    return out_texts, out_images

# ==============================================================================
# LSB UTILS (FIXED OVERFLOW)
# ==============================================================================
def embed_bits(cover_tensor, data_bytes, bpc=2):
    img_arr = tensor2rgb_u8(cover_tensor)
    flat = img_arr.reshape(-1)
    
    total_len = len(data_bytes)
    full_payload = struct.pack(">I", total_len) + data_bytes
    payload_bits = np.unpackbits(np.frombuffer(full_payload, dtype=np.uint8))
    
    capacity_bits = flat.size * bpc
    if payload_bits.size > capacity_bits:
        raise ValueError(f"Payload exceeds capacity ({payload_bits.size} bits vs {capacity_bits})")
        
    # FIX: Utilisation de masques hexadécimaux (0xFE, 0xFC) au lieu de (~1, ~3)
    # Cela évite la création d'entiers négatifs (-2, -4) qui causent l'Overflow sur uint8
    if bpc == 1:
        # Masque 11111110 (254 ou 0xFE) pour effacer le dernier bit
        flat[:payload_bits.size] = (flat[:payload_bits.size] & 0xFE) | payload_bits
    elif bpc == 2:
        if payload_bits.size % 2 != 0: payload_bits = np.append(payload_bits, 0)
        pairs = payload_bits.reshape(-1, 2)
        val_2bit = (pairs[:, 0] << 1) | pairs[:, 1]
        
        # Masque 11111100 (252 ou 0xFC) pour effacer les 2 derniers bits
        flat[:val_2bit.size] = (flat[:val_2bit.size] & 0xFC) | val_2bit

    restored = flat.reshape(img_arr.shape)
    return torch.from_numpy(restored.astype(np.float32) / 255.0).unsqueeze(0), len(full_payload)

def extract_bits(stego_tensor, passphrase, bpc=2):
    img_arr = tensor2rgb_u8(stego_tensor)
    flat = img_arr.reshape(-1)
    
    len_bits_needed = 32
    if bpc == 1:
        raw_bits = flat[:len_bits_needed] & 1
    else:
        raw_vals = flat[:16] & 3
        raw_bits = np.unpackbits(raw_vals.reshape(-1, 1), axis=1)[:, -2:].flatten()
        
    length_bytes = np.packbits(raw_bits).tobytes()
    payload_len = struct.unpack(">I", length_bytes)[0]
    
    total_bits_needed = (4 + payload_len) * 8
    
    if bpc == 1:
        raw_bits = flat[:total_bits_needed] & 1
    else:
        pixels_needed = (total_bits_needed + 1) // 2
        raw_vals = flat[:pixels_needed] & 3
        b1 = (raw_vals >> 1) & 1
        b0 = raw_vals & 1
        raw_bits = np.column_stack((b1, b0)).flatten()[:total_bits_needed]

    full_data = np.packbits(raw_bits).tobytes()
    encrypted_blob = full_data[4:] 
    
    return decrypt_blob(encrypted_blob, passphrase)


# ==============================================================================
# NODES
# ==============================================================================

class OrionSuperStegoEmbed:


    def execute(self, cover_image, passphrase, mode, hidden_img_format, jpeg_quality, filename_prefix, **kwargs):
        if not passphrase: return (cover_image, "❌ Erreur: Mot de passe requis.")
        
        texts = [kwargs.get(f"text_{i}", "") for i in range(1, 11)]
        images = [kwargs.get(f"image_{i}", None) for i in range(1, 5)]

        img_fmt = "PNG" if "PNG" in hidden_img_format else "JPEG"
        try:
            payload = pack_payload(texts, images, img_fmt, jpeg_quality)
        except (OSError, ValueError, struct.error):
            return (cover_image, "❌ Packing failed. Check text, images and format.")

        encrypted_blob = encrypt_blob(payload, passphrase)
        bpc = 1 if "1 bit" in mode else 2
        
        try:
            stego_tensor, total_size = embed_bits(cover_image, encrypted_blob, bpc)
        except ValueError as e:
             return (cover_image, f"❌ Capacity error: {e}")

        output_dir = folder_paths.get_output_directory()
        import os
        count = 0
        while True:
            fn = f"{filename_prefix}_{count:05d}.png"
            fp = os.path.join(output_dir, fn)
            if not os.path.exists(fp): break
            count += 1
            
        t = stego_tensor[0].cpu().numpy()
        Image.fromarray((t*255).astype(np.uint8)).save(fp, "PNG")

        return (stego_tensor, f"✅ Vault created!\nSize: {total_size/1024:.2f} KB\nSaved: {fn}")
