"""SAM 3.1 prompt encoding. clip.bpe.gz contains the 48,894 merges used by
the model from OpenAI CLIP, clip/bpe_simple_vocab_16e6.txt.gz.

MIT License

Copyright (c) 2021 OpenAI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from functools import lru_cache
import gzip
import html
from pathlib import Path
import unicodedata


@lru_cache(maxsize=1)
def _encoder():
    from tokenizers.models import BPE

    # CLIP's initial vocabulary orders printable bytes first, then maps the
    # remaining bytes to consecutive code points outside the Latin-1 range.
    printable = [i for i in range(256) if 33 <= i <= 126 or 161 <= i <= 172 or i >= 174]
    rest = [i for i in range(256) if i not in printable]
    alphabet = [chr(i) for i in printable] + [chr(256 + i) for i in range(len(rest))]
    table = dict(zip(printable + rest, alphabet))
    with gzip.open(Path(__file__).with_name("clip.bpe.gz"), "rt", encoding="utf-8") as file:
        merges = [tuple(row.split()) for row in file]
    tokens = alphabet + [ch + "</w>" for ch in alphabet] + [a + b for a, b in merges]
    vocab = {token: i for i, token in enumerate(tokens)}
    return table, BPE(vocab=vocab, merges=merges, end_of_word_suffix="</w>")


def tokenize(prompt):
    import regex
    import torch

    table, encoder = _encoder()
    clean = unicodedata.normalize("NFC", html.unescape(html.unescape(prompt))).strip().lower()
    parts = regex.findall(r"'(?:s|t|re|ve|m|ll|d)|\p{L}+|\p{N}|[^\s\p{L}\p{N}]+", clean)
    ids = [49406]
    for part in parts:
        encoded = "".join(table[b] for b in part.encode("utf-8"))
        ids.extend(token.id for token in encoder.tokenize(encoded))
    if len(ids) == 1 or len(ids) > 31:
        raise ValueError("SAM 3.1 needs a short description (1 to 30 CLIP tokens).")
    ids.append(49407)
    return torch.tensor([ids + [0] * (32 - len(ids))]), (torch.arange(32)[None, :] < len(ids)).long()
