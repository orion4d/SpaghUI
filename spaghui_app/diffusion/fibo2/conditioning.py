"""FIBO captions and Qwen3-VL feature extraction. No network access."""
from functools import lru_cache
import json
import math
import re
from pathlib import Path
import unicodedata
from studio_log import log
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn.functional as F

from . import weights

GROUPS = ((9, 20, 31), (5, 16, 27), (7, 18, 29), (9, 20, 31), (11, 22, 33), (13, 24, 35))
MARK = "<|vision_start|><|image_pad|><|vision_end|>"
EMPTY = dict(short_description="", objects=[], background_setting="", lighting={}, aesthetics={},
             photographic_characteristics={}, style_medium="", context="", artistic_style="")


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def clean(obj):
    if isinstance(obj, dict):
        return {k: v for k, item in obj.items() if k not in ("aesthetic_score", "preference_score")
                and (v := clean(item)) not in (None, "", [], {})}
    if isinstance(obj, list):
        return [v for item in obj if (v := clean(item)) not in (None, "", [], {})]
    return obj


@lru_cache(maxsize=2)
def _font(fallback):
    if not fallback:
        return ImageFont.load_default(size=20)
    return ImageFont.truetype(str(Path(__file__).with_name("fonts") / "DejaVuSans-subset.ttf"), 20)


@lru_cache(maxsize=2048)
def _missing(fallback, char):
    font = _font(fallback)
    glyph, missing = font.getmask(char), font.getmask(chr(0xfffe))
    return glyph.size == missing.size and bytes(glyph) == bytes(missing)


def _layout(text):
    text = unicodedata.normalize("NFC", " ".join(text.split()))
    if not text or len(text) > 4096:
        raise ValueError("A text_render entry needs 1 to 4096 visible characters.")
    # Keep Pillow's training layout for supported text. Use one consistent
    # baseline and kerning across the whole guide when a glyph is missing.
    extra = {ch for ch in text if ord(ch) > 127}
    fallback = any(_missing(False, ch) for ch in extra)
    if fallback:
        try:
            if any(_missing(True, ch) for ch in extra):
                log.warning("FIBO · Some text_render glyphs are unavailable in the bundled font.")
        except OSError as exc:
            raise ValueError("Restore the FIBO fonts directory to render accented text.") from exc
    font = _font(fallback)
    lines = [text[i:i+256] for i in range(0, len(text), 256)]
    boxes = [font.getbbox(line) for line in lines]
    baseline = font.getbbox("Ag")
    heights = [max(b[3]-b[1], baseline[3]-baseline[1])+4 for b in boxes]
    size = (max(b[2]-b[0] for b in boxes)+4, sum(heights))
    return size, font, list(zip(lines, boxes, heights))


def _draw(layout):
    size, font, lines = layout
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    y = 2
    for line, box, height in lines:
        draw.text((2-box[0], y-box[1]), line, fill="black", font=font)
        y += height
    return image


def glyphs(text):
    return _draw(_layout(text))


def _invalid_constant(value):
    raise ValueError("Invalid FIBO JSON number: " + value)


def reference_instruction(text, slots):
    """Translate visible Reference N ports to the compact bank, in one pass."""
    names = {str(slot): ("<image>" if len(slots) == 1 else f"<image_{i}>")
             for i, slot in enumerate(slots, 1)}

    def replace(match):
        if match[1] not in names:
            raise ValueError(f"{match[0]} has no active reference. Check the image connections and Mute settings.")
        return names[match[1]]

    return re.sub(r"<image_([0-9]+)>", replace, text)


def caption(text, images, render=True, *, defer=False, check=lambda: None, slots=None):
    if not text.strip():
        raise ValueError("Enter a FIBO prompt or an edit instruction.")
    if "<|image_pad|>" in text:
        raise ValueError("Use <image_1> and <image_2> in instructions. Image tokens are generated automatically.")
    instruction = None
    content = text
    if text.lstrip().startswith("{"):
        try:
            obj = json.loads(text, parse_constant=_invalid_constant)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid FIBO JSON at line {exc.lineno}, column {exc.colno}.") from exc
        except RecursionError as exc:
            raise ValueError("FIBO JSON nesting is too deep.") from exc
        if "edit_instruction" in obj:
            instruction = obj.pop("edit_instruction")
            if not isinstance(instruction, str) or not instruction.strip():
                raise ValueError("edit_instruction must be a non-empty string.")
        elif images:
            raise ValueError("For JSON edits, add an edit_instruction or enter a plain instruction.")
        content = obj.get("structured_caption", obj)
        if isinstance(content, str):
            if not content.strip():
                raise ValueError("structured_caption cannot be blank.")
        elif isinstance(content, dict):
            if "short_description" in content and not isinstance(content["short_description"], str):
                raise ValueError("short_description must be a string.")
            entries = content.get("text_render", [])
            if not isinstance(entries, list) or len(entries) > 128:
                raise ValueError("text_render must be a JSON list of up to 128 entries.")
            for i, item in enumerate(entries):
                check()
                value = item.get("text") if isinstance(item, dict) else None
                if not isinstance(value, str) or not value.strip() or len(value) > 4096:
                    raise ValueError(f"text_render[{i}].text must be a non-empty string of up to 4096 characters.")
            keep = set(content) == {"short_description", "text_render"}
            content = clean(content)
            if not instruction and not content and not keep:
                raise ValueError("The FIBO caption is empty.")
            if keep:
                content = dict(short_description=content.get("short_description", ""),
                               text_render=content.get("text_render", []))
        else:
            raise ValueError("structured_caption must be an object or a non-empty string.")
    if images and instruction is None:
        instruction, content = text, None
    if instruction is not None and not images:
        raise ValueError("Connect an image to use edit_instruction.")
    if instruction is not None:
        instruction = reference_instruction(instruction, slots if slots is not None else range(1, len(images)+1))
    elif slots is not None and isinstance(content, str) and not text.lstrip().startswith("{"):
        # An edit with all sources disabled must not silently become T2I with dangling markers.
        reference_instruction(content, slots)
    guides = []
    if isinstance(content, dict):
        for item in content.get("text_render", []):
            check()
            item["image_tokens"] = MARK if render else ""
            if render:
                guides.append(_layout(item["text"]) if defer else glyphs(item["text"]))
    if images:
        edit = {("image" if len(images)==1 else f"image_{i+1}"): MARK for i in range(len(images))}
        if content:
            edit["structured_caption"] = content
        edit["edit_instruction"] = instruction
        content = edit
    return (content if isinstance(content, str) else compact(content or {})), guides


@lru_cache(maxsize=1)
def tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(weights.qwen_weights.CONFIG / "processor" / "tokenizer.json"))


def _geometry(size, thumbnail):
    w, h = size
    if thumbnail and max(h, w) > 768:
        scale = 768 / max(h, w)
        h, w = max(1, round(h*scale)), max(1, round(w*scale))
    rows, cols = round(h/32), round(w/32)
    pixels = rows*cols*1024
    if pixels < 3136 or pixels > 1605632:
        low = pixels < 3136
        ratio = math.sqrt((3136 if low else 1605632)/(h*w))/32
        rnd = math.ceil if low else math.floor
        rows, cols = max(1, rnd(h*ratio)), max(1, rnd(w*ratio))
    return (h, w), (rows, cols)


def patches(im, thumbnail):
    rgb = torch.from_numpy(np.array(im.convert("RGB"), copy=True)).permute(2, 0, 1)[None].float()/255.0
    def resize(t, h, w):
        return F.interpolate(t, (h, w), mode="bicubic", antialias=True).mul_(255).round_().clamp_(0, 255).div_(255)
    (h, w), (rows, cols) = _geometry(im.size, thumbnail)
    if (h, w) != rgb.shape[-2:]:
        rgb = resize(rgb, h, w)
    rgb = resize(rgb, rows*32, cols*32)*2-1
    patch = rgb.reshape(3, rows, 2, 16, cols, 2, 16).permute(1, 4, 2, 5, 0, 3, 6)
    return patch.reshape(-1, 3, 1, 16, 16).expand(-1, -1, 2, -1, -1).flatten(1), (rows, cols)


def tokens(text, sizes):
    encoded = tokenizer().encode("<|im_start|>user\n"+text+"<|im_end|>\n<|im_start|>assistant\n",
                                 add_special_tokens=False).ids
    columns = []
    ids = []
    offset = 0
    grids = iter(sizes)
    # Reject oversized input before allocating positions or visual tensors.
    total = len(encoded) + sum(h*w - 1 for h, w in sizes)
    if total > 16384:
        raise ValueError(f"FIBO prompt has {total} tokens, exceeding 16384 including references.")
    if encoded.count(151655) != len(sizes):
        raise ValueError("Qwen3-VL image token count mismatch.")
    for token in encoded:
        if token == 151655:
            h, w = next(grids)
            ids.extend([token]*(h*w))
            columns.extend((offset, offset+r, offset+c) for r in range(h) for c in range(w))
            offset += max(h, w)
        else:
            columns.append((offset,)*3)
            ids.append(token)
            offset += 1
    return torch.tensor([ids]), torch.tensor(columns).T[:, None].contiguous()


def read_images(model, entries, check, device):
    outputs = []
    for source, thumbnail in entries:
        check()
        value, (h, w) = patches(source if thumbnail else _draw(source), thumbnail)
        check()
        out = model(value.to(device, torch.bfloat16), grid_thw=torch.tensor([[1, 2*h, 2*w]], device=device),
                    return_dict=True)
        outputs.append(tuple(v.cpu() for v in (out.pooler_output, *out.deepstack_features)))
        del out, value
    return tuple(torch.cat(t, dim=0) for t in zip(*outputs))


def collect(model, pair, vision, device):
    ids, pos = (v.to(device) for v in pair)
    hidden = model.embed_tokens(ids)
    options = {}
    if vision:
        mask = ids == 151655
        hidden[mask] = vision[0].to(hidden)
        options = dict(visual_pos_masks=mask, deepstack_visual_embeds=[v.to(hidden) for v in vision[1:]])
    captures = {}
    handles = []
    def hook(i):
        def remember(_module, args):
            x = args[0].float()
            normal = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
            captures[i] = normal.to(device="cpu", dtype=torch.bfloat16)
        return remember
    try:
        # States are indexed before each decoder layer, with DeepStack already applied.
        for i in sorted(set().union(*GROUPS)):
            handles.append(model.layers[i].register_forward_pre_hook(hook(i)))
        model(inputs_embeds=hidden, position_ids=pos, use_cache=False, **options)
    finally:
        for handle in handles:
            handle.remove()
    return tuple(torch.cat([captures[i] for i in group], dim=-1) for group in GROUPS)


def encode(ref, prompt, negative, images, cfg, check, slots=None):
    check()
    positive, glyph = caption(prompt, images, defer=True, check=check, slots=slots)
    entries = [(im, True) for im in images] + [(layout, False) for layout in glyph]
    sizes = [_geometry(item.size if thumb else item[0], thumb)[1] for item, thumb in entries]
    requests = {"positive": tokens(positive, sizes)}
    if glyph and not images:
        requests["early"] = tokens(caption(prompt, [], False, check=check)[0], [])
    if cfg != 1.0:
        requests["negative"] = tokens(negative if negative.strip() else compact(EMPTY), [])
    vision = None
    if entries:
        tower = weights.load_cpu(ref, check, weights.qwen, True)
        with weights.phase(tower, ref, "vision", 512*weights.MIB, check):
            vision = read_images(tower, entries, check, weights.GPU)
        del tower
    net = weights.load_cpu(ref, check, weights.qwen, False)
    length = max(pair[0].numel() for pair in requests.values())
    result = {}
    with weights.phase(net, ref, "text", 384*weights.MIB + length*200000, check):
        for name, pair in requests.items():
            check()
            result[name] = collect(net, pair, vision if name=="positive" else None, weights.GPU)
    return result
