# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
import io
import os
import struct
import numpy as np
import torch
from PIL import Image
from Crypto.Cipher import AES
from Crypto.Protocol.KDF import scrypt
from Crypto.Random import get_random_bytes
import media_files as folder_paths # Nécessaire pour gérer les dossiers de sortie Orion4D

# ==============================================================================
# CONFIGURATION
# ==============================================================================
CATEGORY_NAME = "Orion4D_SecretAgent/Steganography/Encrypt"
MAGIC_HEADER = b"ORIONv1"
HEADER_SIZE = 60 

# ==============================================================================
# MOTEUR CRYPTO
# ==============================================================================
def derive_key(passphrase: str, salt: bytes) -> bytes:
    return scrypt(passphrase.encode('utf-8'), salt, 32, N=2**14, r=8, p=1)

def encrypt_data(plaintext: bytes, passphrase: str, associated_data: str = "") -> tuple:
    salt = get_random_bytes(16)
    nonce = get_random_bytes(12) 
    key = derive_key(passphrase, salt)
    cipher = AES.new(key, AES.MODE_GCM, nonce=nonce)
    if associated_data: cipher.update(associated_data.encode('utf-8'))
    ciphertext, tag = cipher.encrypt_and_digest(plaintext)
    return salt, nonce, tag, ciphertext

def decrypt_data(salt: bytes, nonce: bytes, tag: bytes, ciphertext: bytes, passphrase: str, associated_data: str = "") -> bytes:
    key = derive_key(passphrase, salt)
    cipher = AES.new(key, AES.MODE_GCM, nonce=nonce)
    if associated_data: cipher.update(associated_data.encode('utf-8'))
    return cipher.decrypt_and_verify(ciphertext, tag)

# ==============================================================================
# UTILITAIRES TENSOR / IMAGE
# ==============================================================================
def tensor2rgb_u8(img_tensor: torch.Tensor) -> np.ndarray:
    t = img_tensor[0].detach().cpu().numpy()
    t = np.clip(t, 0.0, 1.0)
    arr = (t * 255.0).round().astype(np.uint8)
    if arr.ndim == 2: arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.shape[2] == 1: arr = np.tile(arr, (1, 1, 3))
    elif arr.shape[2] > 3: arr = arr[:, :, :3]
    return arr

def rgb_u8_to_tensor(arr: np.ndarray):
    arr = arr.astype(np.float32) / 255.0
    t = torch.from_numpy(arr).unsqueeze(0)
    return (t,)

# ==============================================================================
# LOGIQUE LSB
# ==============================================================================
def _bytes_to_bits(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    return np.unpackbits(arr)

def _bits_to_bytes(bits: np.ndarray) -> bytes:
    rem = bits.size % 8
    if rem != 0: bits = np.pad(bits, (0, 8 - rem), constant_values=0)
    return np.packbits(bits).tobytes()

def _embed_bits(rgb: np.ndarray, bits: np.ndarray, bpc: int) -> np.ndarray:
    flat = rgb.reshape(-1, 3)
    total_slots = flat.size * bpc
    if bits.size > total_slots: raise ValueError(f"Image trop petite.")
    mask = 0xFF ^ ((1 << bpc) - 1)
    flat_channels = flat.flatten()
    
    if bpc == 1: payload = bits
    else:
        if bits.size % 2 != 0: bits = np.append(bits, 0)
        b_pairs = bits.reshape(-1, 2)
        payload = (b_pairs[:, 0] << 1) | b_pairs[:, 1]
    
    n_pixels_needed = payload.size
    target_area = flat_channels[:n_pixels_needed]
    flat_channels[:n_pixels_needed] = (target_area & mask) | payload.astype(np.uint8)
    return flat_channels.reshape(rgb.shape)

def _extract_bits(rgb: np.ndarray, n_bits_to_read: int, bpc: int) -> np.ndarray:
    flat_channels = rgb.reshape(-1)
    if bpc == 1:
        raw_vals = flat_channels[:n_bits_to_read]
        bits = raw_vals & 1
    else:
        n_vals_needed = (n_bits_to_read + 1) // 2
        raw_vals = flat_channels[:n_vals_needed]
        vals = raw_vals & 3
        b1 = (vals >> 1) & 1
        b2 = vals & 1
        bits = np.column_stack((b1, b2)).flatten()
        bits = bits[:n_bits_to_read]
    return bits.astype(np.uint8)

# ==============================================================================
# HEADER
# ==============================================================================
def _build_header(bpc, h, w, enc_type, salt, nonce, tag, length):
    return (MAGIC_HEADER + bytes([bpc]) + struct.pack(">I", h) + struct.pack(">I", w) +
            bytes([enc_type]) + salt + nonce + tag + struct.pack(">I", length))

def _parse_header(data_bytes):
    if len(data_bytes) < HEADER_SIZE + 5: return None
    if data_bytes[0:7] != MAGIC_HEADER: return None
    bpc = data_bytes[7]
    h = struct.unpack(">I", data_bytes[8:12])[0]
    w = struct.unpack(">I", data_bytes[12:16])[0]
    enc_type = data_bytes[16]
    salt = data_bytes[17:33]
    nonce = data_bytes[33:45]
    tag = data_bytes[45:61]
    length = struct.unpack(">I", data_bytes[61:65])[0]
    return bpc, h, w, enc_type, salt, nonce, tag, length

# ==============================================================================
# NODES (V4 - AVEC SAUVEGARDE INTÉGRÉE)
# ==============================================================================

class OrionStegoEmbed:


    def embed(self, cover_image, secret_image, passphrase, mode, secret_compression_internal, jpeg_quality=85, resize_secret=False, save_stego_image=True, filename_prefix="Stego_Result"):
        
        bpc = 1 if "1 bit" in mode else 2
        cover = tensor2rgb_u8(cover_image)
        H, W, _ = cover.shape
        
        # 1. Prepare Secret
        secret_arr = tensor2rgb_u8(secret_image)
        sh, sw, _ = secret_arr.shape
        secret_pil = Image.fromarray(secret_arr)

        if resize_secret or (sh > H or sw > W):
            ratio = min(W / sw, H / sh)
            new_w = int(sw * ratio)
            new_h = int(sh * ratio)
            secret_pil = secret_pil.resize((new_w, new_h), Image.LANCZOS)
            sh, sw = new_h, new_w

        # 2. Compress Secret (INTERNE)
        buf = io.BytesIO()
        enc_type = 1 # PNG
        if "JPEG" in secret_compression_internal:
            enc_type = 2
            secret_pil.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
        else:
            secret_pil.save(buf, format="PNG", compress_level=9)
        
        plaintext = buf.getvalue()

        # 3. Encrypt
        if not passphrase: return (cover_image, "❌ Erreur : Mot de passe requis.")
        salt, nonce, tag, ciphertext = encrypt_data(plaintext, passphrase)
        
        # 4. Embed
        full_header = _build_header(bpc, sh, sw, enc_type, salt, nonce, tag, len(ciphertext))
        payload = full_header + ciphertext
        payload_bits = _bytes_to_bits(payload)
        
        capacity_bits = H * W * 3 * bpc
        if payload_bits.size > capacity_bits:
             return (cover_image, f"❌ Image trop petite ! Besoin {payload_bits.size/8:.1f} KB.")

        stego_arr = _embed_bits(cover, payload_bits, bpc)
        
        log_msg = f"✅ Secret embedded ({len(payload)} bytes)."

        # 5. SAUVEGARDE AUTOMATIQUE (FORCE PNG)
        if save_stego_image:
            output_dir = folder_paths.get_output_directory()
            
            # Gestion Incrémentale (Filename_001.png)
            counter = 1
            file_name = f"{filename_prefix}_{counter:05d}.png"
            full_path = os.path.join(output_dir, file_name)
            
            while os.path.exists(full_path):
                counter += 1
                file_name = f"{filename_prefix}_{counter:05d}.png"
                full_path = os.path.join(output_dir, file_name)
            
            # Sauvegarde IMPÉRATIVE en PNG pour ne pas casser le LSB
            Image.fromarray(stego_arr).save(full_path, "PNG")
            log_msg += f"\n💾 Saved: {file_name}"

        return rgb_u8_to_tensor(stego_arr) + (log_msg,)
