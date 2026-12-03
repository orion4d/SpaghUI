# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
import torch
import numpy as np
import math
import struct
import heapq
import collections
import re
import os
import media_files as folder_paths
import glob

# Tentative d'import OpenCV pour l'écriture vidéo (Encoder)
try:
    import cv2
    OPENCV_AVAILABLE = True
except ImportError:
    OPENCV_AVAILABLE = False

from PIL import Image

# ==============================================================================
# 1. SHARED COMPRESSION ENGINE
# ==============================================================================
class SymbolicSystemVideo:
    """Moteur de compression (identique au stockage de masse)."""
    def __init__(self):
        self.token_map = {}
        self.reverse_map = {}
        self.huffman_codes = {}
        self.huffman_decode = {}
        self.current_id = 0
        
        for char in "abcdefghijklmnopqrstuvwxyz": self._add(char)
        for char in "0123456789": self._add(char)
        for char in "+-*/=<>!&|^%~@#.,:;\"\'_?`$€(){}[] \n\t": self._add(char)
        keys = ["sin", "cos", "tan", "return", "print", "def", "class", "import", "from", "for", "while", "if", "else"]
        for k in keys: self._add(k)
        for char in "ABCDEFGHIJKLMNOPQRSTUVWXYZ": self._add(char)
        for char in "éèàùçâêîôûëïüÉÈÀÙÇÂÊÎÔÛËÏÜñÑ": self._add(char)
        for i in range(32, 255):
            c = chr(i)
            if c not in self.token_map and self.current_id < 255: self._add(c)
        self.reverse_map[255] = "?"
        self._build_huffman()

    def _add(self, t):
        if t not in self.token_map and self.current_id < 255:
            self.token_map[t] = self.current_id
            self.reverse_map[self.current_id] = t
            self.current_id += 1

    def _build_huffman(self):
        freqs = collections.defaultdict(int)
        for t, idx in self.token_map.items():
            w = 1
            if t in " esaintlrucodmpé": w = 50
            if t in "0123456789": w = 30
            freqs[idx] = w
        freqs[255] = 1
        heap = [[w, [[sym, ""]]] for sym, w in freqs.items()]
        heapq.heapify(heap)
        while len(heap) > 1:
            lo = heapq.heappop(heap)
            hi = heapq.heappop(heap)
            for pair in lo[1]: pair[1] = '0' + pair[1]
            for pair in hi[1]: pair[1] = '1' + pair[1]
            heapq.heappush(heap, [lo[0] + hi[0], lo[1] + hi[1]])
        if heap:
            for sym, code in heap[0][1]:
                self.huffman_codes[sym] = code
                self.huffman_decode[code] = sym

    def compress(self, text, mode):
        if mode == "brut_ascii": return text.encode('utf-8', errors='ignore')
        pattern = r"([a-zA-Zéèàùçâêîôûëïü]+|[0-9]+|\n|[ \t]|\S)"
        tokens = re.findall(pattern, text)
        ids = []
        for t in tokens:
            if t in self.token_map: ids.append(self.token_map[t])
            else: ids.extend([self.token_map.get(c, 255) for c in t])
        bits = []
        if mode == "huffman":
            for i in ids: bits.extend([int(b) for b in self.huffman_codes.get(i, "")])
        else:
            for i in ids: bits.extend([(i >> (7-b)) & 1 for b in range(8)])
        ba = bytearray()
        for i in range(0, len(bits), 8):
            byte = bits[i:i+8]
            val = 0
            for b in byte: val = (val << 1) | b
            if len(byte) < 8: val <<= (8 - len(byte))
            ba.append(val)
        return bytes(ba)

    def decompress(self, data_bytes, mode):
        if mode == "brut_ascii": return data_bytes.decode('utf-8', errors='ignore')
        bits = []
        for b in data_bytes:
            for i in range(8): bits.append((b >> (7-i)) & 1)
        decoded = []
        if mode == "huffman":
            idx, n = 0, len(bits)
            while idx < n:
                code = ""
                for k in range(20):
                    if idx+k >= n: break
                    code += str(bits[idx+k])
                    if code in self.huffman_decode:
                        decoded.append(self.reverse_map.get(self.huffman_decode[code], "?"))
                        idx += k + 1
                        break
                else: idx += 1
        else:
            for i in range(0, len(bits)//8 * 8, 8):
                val = 0
                for b in bits[i:i+8]: val = (val << 1) | b
                decoded.append(self.reverse_map.get(val, "?"))
        return "".join(decoded)

SYSTEM = SymbolicSystemVideo()

# ==============================================================================
# 2. ENCODER (SAVE TO DISK)
# ==============================================================================

class OrionPixelVideoEncoder:
    """
    Encode le texte et sauvegarde directement le résultat sur le disque.
    Choix : Vidéo AVI (Lossless FFV1) ou Séquence d'Images PNG.
    """


    def encode_video_save(self, text, filename_prefix, sub_folder, export_mode, width, height, fps, compression):
        # 1. Gestion Dossier
        output_dir = folder_paths.get_output_directory()
        full_output_dir = os.path.join(output_dir, sub_folder)
        if not os.path.exists(full_output_dir):
            os.makedirs(full_output_dir, exist_ok=True)

        # 2. Compression
        full_data = SYSTEM.compress(text, compression)
        total_bytes = len(full_data)
        
        # Header Overhead = 16 bytes
        capacity_per_frame = (width * height * 3) - 16
        if capacity_per_frame < 1: return ("", "Error: Resolution too small.")

        num_frames = math.ceil(total_bytes / capacity_per_frame)
        if not 1 <= num_frames <= 10000:
            raise ValueError("The video must contain 1 to 10,000 frames.")
        chunks = [full_data[i:i + capacity_per_frame] for i in range(0, total_bytes, capacity_per_frame)]

        print(f"🎬 Pixel Video: {num_frames} frames generated.")

        # 3. Préparation Vidéo
        video_writer = None
        save_path = ""
        
        if "Video" in export_mode:
            if not OPENCV_AVAILABLE: return ("", "Error: OpenCV not available for video.")
            
            save_path = os.path.join(full_output_dir, f"{filename_prefix}.avi")
            
            # Codec FFV1 (Lossless) - Indispensable pour ne pas corrompre les données
            fourcc = cv2.VideoWriter_fourcc(*'FFV1') 
            video_writer = cv2.VideoWriter(save_path, fourcc, float(fps), (width, height))
            
            if not video_writer.isOpened():
                raise ValueError("The lossless FFV1 video codec is unavailable.")

        # 4. Génération
        for i, chunk in enumerate(chunks):
            chunk_len = len(chunk)
            # Header PMV1
            header = struct.pack('<4sIII', b'PMV1', i, num_frames, chunk_len)
            frame_payload = header + chunk
            
            # Création Frame (RGB)
            total_frame_bytes = width * height * 3
            flat_frame = np.zeros(total_frame_bytes, dtype=np.uint8)
            flat_frame[:len(frame_payload)] = np.frombuffer(frame_payload, dtype=np.uint8)
            img_rgb = flat_frame.reshape((height, width, 3))
            
            if "Video" in export_mode:
                # OpenCV = BGR
                img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
                video_writer.write(img_bgr)
            else:
                # Séquence PNG
                frame_name = f"{filename_prefix}_{i:05d}.png"
                frame_path = os.path.join(full_output_dir, frame_name)
                Image.fromarray(img_rgb).save(frame_path)
                if i == 0: save_path = full_output_dir

        if video_writer: video_writer.release()

        stats = f"✅ Saved: {save_path}\nFrames: {num_frames}\nMode: {compression}"
        return (save_path, stats)


# ==============================================================================
# 3. DECODER (NATIVE VIDEO INPUT)
# ==============================================================================
