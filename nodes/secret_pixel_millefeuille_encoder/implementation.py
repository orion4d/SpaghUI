# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
import torch
import numpy as np
import struct
import re
import heapq
import math
import collections

# ==============================================================================
# 1. CORE LOGIC : SYMBOLIC SYSTEM
# ==============================================================================

class SymbolicSystem:
    """Gère la conversion Texte <-> Symboles (0-255) et Huffman."""
    
    def __init__(self):
        self.token_map = {}   # str -> int
        self.reverse_map = {} # int -> str
        self.special_tokens = []
        self.huffman_codes = {}
        self.huffman_decode = {}
        self.current_id = 0
        
        # 1. Base construction
        for char in "abcdefghijklmnopqrstuvwxyz": self._add_seq(char)
        for char in "0123456789": self._add_seq(char)
        ops = "+-*/=<>!&|^%~@#.,:;\"\'_?`$€"
        for char in ops: self._add_seq(char)
        structs = "(){}[] " 
        for char in structs: self._add_seq(char)
        self._add_seq("\n")
        self._add_seq("\t")
            
        # 2. Keywords
        math_keys = ["sin", "cos", "tan", "log", "ln", "exp", "sqrt", "int", "sum", 
                     "pi", "theta", "rho", "phi", "inf", "lim", "dx", "dy", "dz",
                     "return", "print", "def", "class", "import", "from"]
        for key in math_keys:
            self._add_seq(key)
            self.special_tokens.append(key)
            
        # 3. Uppercase & Accents
        for char in "ABCDEFGHIJKLMNOPQRSTUVWXYZ": self._add_seq(char)
        accents = "éèàùçâêîôûëïüÉÈÀÙÇÂÊÎÔÛËÏÜñÑäöüß"
        for char in accents: self._add_seq(char)
            
        # 4. Fill remaining ASCII
        for i in range(32, 255):
            c = chr(i)
            if c not in self.token_map and self.current_id < 255:
                self._add_seq(c)

        # 5. Fallback ID
        self.unknown_id = 255
        self.reverse_map[255] = "?"
        
        self._build_static_huffman()

    def _add_seq(self, token):
        if token not in self.token_map and self.current_id < 255:
            self.token_map[token] = self.current_id
            self.reverse_map[self.current_id] = token
            self.current_id += 1

    def _build_static_huffman(self):
        freqs = collections.defaultdict(int)
        for t, idx in self.token_map.items():
            weight = 1
            if t in " esaintlrucodmpé": weight = 50
            elif t in "\n": weight = 45
            elif t in "0123456789": weight = 30
            freqs[idx] = weight
            
        if self.unknown_id not in freqs: freqs[self.unknown_id] = 1
        
        heap = []
        for sym, weight in freqs.items():
            heapq.heappush(heap, [weight, [[sym, ""]]])
            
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

    def tokenize(self, text):
        special_pattern = "|".join(map(re.escape, sorted(self.special_tokens, key=len, reverse=True)))
        pattern = f"({special_pattern}|[0-9]+|[a-zA-ZéèàùçâêîôûëïüÉÈÀÙÇÂÊÎÔÛËÏÜñÑ]+|\\n|[ \\t]|\\S)"
        tokens = re.findall(pattern, text)
        ids = []
        for t in tokens:
            if t in self.token_map:
                ids.append(self.token_map[t])
            else:
                for char in t:
                    ids.append(self.token_map.get(char, self.unknown_id))
        return ids

    def detokenize(self, ids):
        return "".join([self.reverse_map.get(i, "?") for i in ids])

    def encode_bits(self, ids, use_huffman=False):
        bits = []
        if use_huffman:
            for i in ids:
                code = self.huffman_codes.get(i, self.huffman_codes.get(self.unknown_id))
                bits.extend([int(b) for b in code])
        else:
            for i in ids:
                val = i if i is not None else 255
                for b in range(8): bits.append((val >> (7-b)) & 1)
        return bits

    def decode_bits(self, bits, use_huffman=False):
        ids = []
        if use_huffman:
            idx = 0; n = len(bits)
            while idx < n:
                curr_code = ""
                found = False
                for k in range(24): # Max depth safety
                    if idx + k >= n: break
                    curr_code += str(bits[idx+k])
                    if curr_code in self.huffman_decode:
                        ids.append(self.huffman_decode[curr_code])
                        idx += k + 1
                        found = True
                        break
                if not found: idx += 1 
        else:
            num_bytes = len(bits) // 8
            for i in range(num_bytes):
                val = 0
                for b in range(8): val = (val << 1) | bits[i*8 + b]
                ids.append(val)
        return ids

SYSTEM = SymbolicSystem()

# ==============================================================================
# 2. UTILS (RGB PACKING + HEADER SIGNATURE)
# ==============================================================================

def pack_bits_to_pixels(bit_streams, width, height_override=0):
    # 1. Bits to Bytes
    byte_streams = []
    for bs in bit_streams:
        rem = len(bs) % 8
        if rem: bs = bs + [0]*(8-rem)
        byte_streams.append(np.packbits(np.array(bs, dtype=np.uint8)))

    # 2. Header: Signature (4B) + 4 Lengths (8B each) = 36 bytes
    # Requires 12 pixels (12*3 = 36 bytes)
    magic = b'PMF2' # Magic Signature V2
    header_bytes = magic
    for s in bit_streams:
        header_bytes += struct.pack('<q', len(s)) # int64
    
    header_pixels_count = 12

    # 3. Payload Layout
    len_r = len(byte_streams[0])
    len_g = len(byte_streams[1])
    len_b = len(byte_streams[2]) + len(byte_streams[3])
    
    max_bytes = max(len_r, len_g, len_b)
    payload_pixels = max_bytes
    total_pixels = header_pixels_count + payload_pixels
    
    if height_override > 0:
        height = height_override
        if width * height < total_pixels:
            height = math.ceil(total_pixels / width)
    else:
        height = math.ceil(total_pixels / width)
        height = max(height, 64)

    # 4. Fill Buffer
    buffer = np.zeros((height, width, 4), dtype=np.uint8)
    flat_view = buffer.reshape(-1, 4)
    
    # Header
    flat_view[0:12, 0:3] = np.frombuffer(header_bytes, dtype=np.uint8).reshape(12, 3)
    flat_view[0:12, 3] = 255 
    
    # Payload
    data_area = flat_view[12:]
    limit = len(data_area)

    # R
    l = min(len(byte_streams[0]), limit)
    data_area[:l, 0] = byte_streams[0][:l]
    # G
    l = min(len(byte_streams[1]), limit)
    data_area[:l, 1] = byte_streams[1][:l]
    # B (Dual Flux)
    s3, s4 = byte_streams[2], byte_streams[3]
    l3 = min(len(s3), limit)
    data_area[:l3, 2] = s3[:l3]
    
    rem = limit - l3
    if rem > 0:
        l4 = min(len(s4), rem)
        data_area[l3:l3+l4, 2] = s4[:l4]

    data_area[:, 3] = 255 # Full Alpha
    return buffer, height, [len(b) for b in bit_streams]

def unpack_pixels_to_bits(image_tensor):
    img = (image_tensor[0].cpu().numpy() * 255.0).round().astype(np.uint8)
    flat_view = img.reshape(-1, 4)
    
    # 1. Header Check
    header_raw = flat_view[0:12, 0:3].tobytes()
    magic = header_raw[:4]
    
    if magic != b'PMF2':
        return [[],[],[],[]], f"❌ Invalid Magic Header: {magic} (Expected PMF2)"

    try:
        lengths = struct.unpack('<qqqq', header_raw[4:36])
    except struct.error:
        return [[], [], [], []], "❌ Header corrupted"

    # R and G each have one channel. The last two streams share B, byte-aligned.
    capacity = len(flat_view) - 12
    sizes = [(length + 7) // 8 for length in lengths]
    if min(lengths) < 0 or max(sizes[0], sizes[1], sizes[2] + sizes[3]) > capacity:
        return [[], [], [], []], "❌ Invalid stream lengths or truncated image"

    # 2. Payload
    data_area = flat_view[12:]
    streams = []
    
    # R
    n_bytes = math.ceil(lengths[0]/8)
    bits = np.unpackbits(data_area[:min(n_bytes, len(data_area)), 0])
    streams.append(bits[:lengths[0]].tolist())
    
    # G
    n_bytes = math.ceil(lengths[1]/8)
    bits = np.unpackbits(data_area[:min(n_bytes, len(data_area)), 1])
    streams.append(bits[:lengths[1]].tolist())
    
    # B (Dual)
    len3, len4 = lengths[2], lengths[3]
    b3_bytes = math.ceil(len3/8)
    b4_bytes = math.ceil(len4/8)
    
    total_b = data_area[:, 2]
    
    # Flux 3
    if b3_bytes <= len(total_b):
        bits = np.unpackbits(total_b[:b3_bytes])
        streams.append(bits[:len3].tolist())
    else: streams.append([])
    
    # Flux 4
    if b3_bytes < len(total_b):
        start = b3_bytes
        end = min(start + b4_bytes, len(total_b))
        bits = np.unpackbits(total_b[start:end])
        streams.append(bits[:len4].tolist())
    else: streams.append([])

    return streams, list(lengths)

# ==============================================================================
# 3. NODES
# ==============================================================================

class PixelMillefeuilleEncoder:


    def encode(self, flux_1_red, flux_2_green, flux_3_blue_main, flux_4_blue_meta, width, compression):
        texts = [flux_1_red, flux_2_green, flux_3_blue_main, flux_4_blue_meta]
        bit_streams = []
        
        for txt in texts:
            if compression == "brut_ascii":
                b = txt.encode('utf-8', errors='ignore')
                bits = []
                for byte in b:
                    for i in range(8): bits.append((byte >> (7-i)) & 1)
                bit_streams.append(bits)
            else:
                tokens = SYSTEM.tokenize(txt)
                use_huff = (compression == "huffman")
                bits = SYSTEM.encode_bits(tokens, use_huffman=use_huff)
                bit_streams.append(bits)

        img_np, final_h, lens = pack_bits_to_pixels(bit_streams, width)
        img_tensor = torch.from_numpy(img_np).float() / 255.0
        img_tensor = img_tensor.unsqueeze(0)
        
        info = f"Dim: {width}x{final_h} | Bits: {lens} | Mode: {compression}"
        print(f"[PixelMillefeuille] {info}")
        return (img_tensor, info)
