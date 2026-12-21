# CLIP vocabulary (assets/bpe_simple_vocab_16e6.txt.gz)
# MIT License
#
# Copyright (c) 2021 OpenAI
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""SDXL Base text conditioning from both CLIP towers in a local checkpoint."""

from functools import lru_cache
import gzip
from itertools import islice
from pathlib import Path
from typing import NamedTuple

from .weights import _assign, _component


_CLIP_L = "conditioner.embedders.0.transformer.text_model."
_CLIP_G = "conditioner.embedders.1.model."
_BOS, _EOS = 49406, 49407
_CONTEXT = 77


class TextFeatures(NamedTuple):
    hidden: object
    pooled: object

    @property
    def shape(self):
        return self.hidden.shape

    @property
    def nbytes(self):
        return self.hidden.nbytes + self.pooled.nbytes


@lru_cache(maxsize=1)
def _tokenizer():
    from transformers import CLIPTokenizer
    from transformers.convert_slow_tokenizer import bytes_to_unicode

    # CLIP uses the first 48,894 merges of OpenAI's larger BPE table.
    path = Path(__file__).with_name("assets") / "bpe_simple_vocab_16e6.txt.gz"
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        next(stream)  # version header
        merges = [tuple(line.split()) for line in islice(stream, _BOS - 512)]
    alphabet = list(bytes_to_unicode().values())
    tokens = alphabet + [char + "</w>" for char in alphabet]
    tokens.extend("".join(pair) for pair in merges)
    tokens.extend(("<|startoftext|>", "<|endoftext|>"))
    vocab = {token: i for i, token in enumerate(tokens)}
    if len(vocab) != _EOS + 1:
        raise ValueError("Invalid SDXL CLIP vocabulary.")
    return CLIPTokenizer(vocab=vocab, merges=merges, model_max_length=_CONTEXT).backend_tokenizer


def _encoders():
    import torch
    from transformers import CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection

    large = CLIPTextConfig(
        hidden_size=768, intermediate_size=3072, projection_dim=768, num_hidden_layers=12,
        num_attention_heads=12, hidden_act="quick_gelu", pad_token_id=_EOS,
        max_position_embeddings=_CONTEXT, bos_token_id=_BOS, eos_token_id=_EOS,
    )
    giant = CLIPTextConfig(
        hidden_size=1280, intermediate_size=5120, projection_dim=1280, num_hidden_layers=32,
        num_attention_heads=20, hidden_act="gelu", pad_token_id=0,
        max_position_embeddings=_CONTEXT, bos_token_id=_BOS, eos_token_id=_EOS,
    )
    return torch.nn.ModuleDict({
        "clip_l": CLIPTextModel(large),
        "clip_g": CLIPTextModelWithProjection(giant),
    })


def load_text(path, dtype, check):
    """Load only the SDXL text weights, leaving both towers on the CPU."""
    import torch
    from diffusers.loaders.single_file_utils import convert_open_clip_checkpoint

    weights = _component(path, (_CLIP_L, _CLIP_G), check)
    if not weights:
        raise ValueError("Choose an SDXL Base checkpoint with both CLIP text encoders.")
    with torch.device("meta"):
        module = _encoders()
    # Position IDs are non-persistent buffers in Transformers. Older checkpoints
    # sometimes store them, but the canonical positions are always 0..76.
    for tower in (module.clip_l, module.clip_g.text_model):
        tower.embeddings.position_ids = torch.arange(_CONTEXT, device="cpu").unsqueeze(0)
    weights.pop(_CLIP_L + "embeddings.position_ids", None)
    large = {key.removeprefix(_CLIP_L): weights.pop(key) for key in list(weights) if key.startswith(_CLIP_L)}
    _assign(module.clip_l, large, dtype, check, "CLIP-L")
    # OpenCLIP packs QKV together and stores the text projection transposed.
    giant = convert_open_clip_checkpoint(module.clip_g, weights, prefix=_CLIP_G)
    del weights
    _assign(module.clip_g, giant, dtype, check, "CLIP-G")
    return module.eval()


def _chunks(prompt):
    tokens = _tokenizer().encode(prompt, add_special_tokens=False).ids
    if len(tokens) > 4096:
        raise ValueError("The SDXL prompt exceeds 4096 tokens.")
    width = _CONTEXT - 2
    for start in range(0, max(1, len(tokens)), width):
        ids = [_BOS, *tokens[start:start + width], _EOS]
        padding = _CONTEXT - len(ids)
        yield ids + [_EOS] * padding, ids + [0] * padding


def condition(module, prompt, check):
    """Concatenate raw penultimate states and pool the first chunk through CLIP-G."""
    import torch

    device = module.clip_l.embeddings.token_embedding.weight.device
    chunks, pooled = [], None
    with torch.inference_mode():
        for large_ids, giant_ids in _chunks(prompt):
            check()
            large = module.clip_l(torch.tensor([large_ids], device=device), output_hidden_states=True)
            check()
            giant = module.clip_g(torch.tensor([giant_ids], device=device), output_hidden_states=True)
            hidden = torch.cat((large.hidden_states[-2], giant.hidden_states[-2]), dim=-1)
            chunks.append(hidden.cpu())
            if pooled is None:
                pooled = giant.text_embeds.cpu()
    return TextFeatures(torch.cat(chunks, dim=1), pooled)
