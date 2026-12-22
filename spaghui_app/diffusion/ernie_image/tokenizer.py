"""Tekken v11 byte BPE from the text checkpoint. No external tokenizer files."""
import base64
import codecs
import hashlib
import heapq
import json
from functools import lru_cache
from threading import Lock
from weakref import WeakValueDictionary

import regex
import torch

# The vocabulary is data. Never execute patterns supplied by a checkpoint.
WORDS = regex.compile(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


class Tekken:
    def __init__(self, data):
        spec = json.loads(data)
        cfg = spec["config"]
        if (cfg["default_vocab_size"], cfg["default_num_special_tokens"]) != (131072, 1000):
            raise ValueError("Expected the embedded Ministral 3B Tekken vocabulary.")
        self.vocab = {base64.b64decode(t["token_bytes"], validate=True): t["rank"]+1000
                      for t in spec["vocab"] if 0 <= t["rank"] < 130072}
        self.special = {t["token_str"]:t["rank"] for t in spec["special_tokens"]}
        if len(self.special) != 1000 or set(self.special.values()) != set(range(1000)):
            raise ValueError("Invalid Tekken special tokens.")
        self.split = regex.compile(r"(\L<specials>)", specials=self.special.keys())
        self.pieces = {i: piece for piece, i in self.vocab.items()}
        if len(self.pieces) != 130072 or any(bytes([i]) not in self.vocab for i in range(256)):
            raise ValueError("Incomplete ERNIE Tekken vocabulary.")

    def _encode_word(self, word):
        if word in self.vocab:
            return [self.vocab[word]]
        # Only the pairs on either side of a merge need re-evaluating.
        size = len(word)
        after = list(range(1, size+2))
        before = list(range(-1, size))
        pairs = []

        def push(i):
            if 0 <= i < size and after[i] < size:
                end = after[after[i]]
                rank = self.vocab.get(word[i:end])
                if rank is not None:
                    heapq.heappush(pairs, (rank, i, end))

        for i in range(size-1):
            push(i)
        while pairs:
            _, i, end = heapq.heappop(pairs)
            j = after[i]
            if j < 0 or j >= size or after[j] != end:
                continue
            after[i], after[j], before[end] = end, -1, i
            push(before[i])
            push(i)
        return [self.vocab[word[i:j]] for i, j in enumerate(after[:-1]) if j >= 0]

    def encode(self, text, *, bos=True, limit=2048, allow_special=True):
        result = [1] if bos else []
        parts = self.split.split(text) if allow_special else (text,)
        for part in parts:
            if allow_special and part in self.special:
                result.append(self.special[part])
            else:
                for match in WORDS.finditer(part):
                    result.extend(self._encode_word(match.group().encode("utf-8")))
                    if len(result) > limit:
                        break
            if len(result) > limit:
                raise ValueError(f"Shorten the ERNIE prompt to {limit} tokens or fewer.")
        return result

    def decode(self, tokens, *, trim_incomplete=False):
        data = b"".join(self.pieces[t] for t in tokens if t >= 1000)
        # Incremental decoding leaves an unfinished final byte sequence pending.
        return codecs.utf_8_decode(data, "replace", not trim_incomplete)[0]


# The two encoders and the enhancer carry the same embedded vocabulary.
# Share parsed data without retaining the bytes or pinning evicted entries.
_vocabularies = WeakValueDictionary()
_vocab_lock = Lock()


@lru_cache(maxsize=3)
def _load(path, signature):
    from safetensors import safe_open
    with safe_open(str(path), framework="pt", device="cpu") as ck:
        if "tekken_model" not in ck.keys():
            raise ValueError("Select the Comfy-Org Ministral 3B file with its embedded Tekken tokenizer.")
        t = ck.get_tensor("tekken_model")
        if t.dtype != torch.uint8 or t.ndim != 1 or t.numel() > 32*1024**2:
            raise ValueError("Invalid ERNIE tokenizer data.")
        data = t.numpy()
        key = hashlib.sha256(data).digest()
        with _vocab_lock:
            tok = _vocabularies.get(key)
            if tok is None:
                tok = Tekken(data.tobytes())
                _vocabularies[key] = tok
            return tok


def tokenizer(ref):
    return _load(ref.path, ref.signature)
