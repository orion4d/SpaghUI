# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
import torch
import numpy as np
import math
import struct
import heapq
import collections
import re
from PIL import Image

# ==============================================================================
# 1. ENGINE : SYMBOLIC SYSTEM (Compression Core)
# ==============================================================================
class SymbolicSystem:
    """Moteur de compression partagé (Huffman/Alphabet)"""
    def __init__(self):
        self.token_map = {}
        self.reverse_map = {}
        self.huffman_codes = {}
        self.huffman_decode = {}
        self.current_id = 0
        self.unknown_id = 255
        
        # Initialisation Base
        for char in "abcdefghijklmnopqrstuvwxyz": self._add(char)
        for char in "0123456789": self._add(char)
        for char in "+-*/=<>!&|^%~@#.,:;\"\'_?`$€(){}[] \n\t": self._add(char)
        
        # Keywords & Upper
        keys = ["sin", "cos", "tan", "return", "print", "def", "class", "import"]
        for k in keys: self._add(k)
        for char in "ABCDEFGHIJKLMNOPQRSTUVWXYZ": self._add(char)
        for char in "éèàùçâêîôûëïüÉÈÀÙÇÂÊÎÔÛËÏÜñÑ": self._add(char)
        
        # Fill ASCII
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
        if mode == "brut_ascii":
            return text.encode('utf-8', errors='ignore')
            
        # Tokenization
        pattern = r"([a-zA-Zéèàùçâêîôûëïü]+|[0-9]+|\n|[ \t]|\S)"
        tokens = re.findall(pattern, text)
        ids = []
        for t in tokens:
            if t in self.token_map: ids.append(self.token_map[t])
            else: ids.extend([self.token_map.get(c, 255) for c in t])
            
        # Encoding
        bits = []
        if mode == "huffman":
            for i in ids: bits.extend([int(b) for b in self.huffman_codes.get(i, "")])
        else: # alphabet
            for i in ids: bits.extend([(i >> (7-b)) & 1 for b in range(8)])
            
        # Bits to Bytes
        ba = bytearray()
        for i in range(0, len(bits), 8):
            byte = bits[i:i+8]
            val = 0
            for b in byte: val = (val << 1) | b
            if len(byte) < 8: val <<= (8 - len(byte)) # Padding last byte
            ba.append(val)
        return bytes(ba)

    def decompress(self, data_bytes, mode):
        if mode == "brut_ascii":
            return data_bytes.decode('utf-8', errors='ignore')
            
        # Bytes to Bits
        bits = []
        for b in data_bytes:
            for i in range(8): bits.append((b >> (7-i)) & 1)
            
        decoded = []
        if mode == "huffman":
            idx, n = 0, len(bits)
            while idx < n:
                code = ""
                for k in range(20): # Max depth
                    if idx+k >= n: break
                    code += str(bits[idx+k])
                    if code in self.huffman_decode:
                        decoded.append(self.reverse_map.get(self.huffman_decode[code], "?"))
                        idx += k + 1
                        break
                else: idx += 1
        else: # alphabet
            for i in range(0, len(bits)//8 * 8, 8):
                val = 0
                for b in bits[i:i+8]: val = (val << 1) | b
                decoded.append(self.reverse_map.get(val, "?"))
                
        return "".join(decoded)

SYSTEM = SymbolicSystem()

# ==============================================================================
# 2. NODES
# ==============================================================================

class OrionMassStorageWrite:
    """
    Stockage de Masse (Compression V2).
    - Format Carré RVB.
    - Header intégré (Taille exacte).
    - Min size : 4px.
    """


    def write_data(self, text, compression, min_size):
        # 1. Compression
        data = SYSTEM.compress(text, compression)
        data_len = len(data)
        
        # 2. Header (12 bytes = 4 pixels)
        # Magic (4s) + Length (q = int64)
        header = struct.pack('<4sq', b'PMS2', data_len)
        full_payload = header + data
        total_len = len(full_payload)
        
        # 3. Calcul Taille Carrée
        pixels_needed = math.ceil(total_len / 3)
        side = math.ceil(math.sqrt(pixels_needed))
        
        # Ajustement min_size et multiple de 2 (pour vidéo/encodeurs)
        side = max(side, min_size)
        if side % 2 != 0: side += 1
            
        capacity = side * side * 3
        
        # 4. Remplissage
        flat = np.zeros(capacity, dtype=np.uint8)
        # Copie des données
        flat[:total_len] = np.frombuffer(full_payload, dtype=np.uint8)
        
        # 5. Image
        img = flat.reshape((side, side, 3))
        tensor = torch.from_numpy(img.astype(np.float32) / 255.0).unsqueeze(0)
        
        stats = f"📦 Storage (PMS2):\n- Mode: {compression}\n- Data: {data_len} bytes\n- Size: {side}x{side} px"
        return (tensor, stats)
