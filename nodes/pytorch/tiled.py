"""Bounded RGB tile inference. Blend horizontal strips, then blend strips vertically."""
from PIL import Image

from imaging import MAX_IMAGE_PIXELS
from .inference import load_model, read_model

FILTERS = {
    "nearest-exact": Image.Resampling.NEAREST, "area": Image.Resampling.BOX,
    "bilinear": Image.Resampling.BILINEAR, "bicubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS,
}


def spans(length, target, tile, overlap):
    """Match adjacent boundaries even for non-integral scales and short last tiles."""
    start = end = 0
    while end < length:
        end = min(start + tile, length)
        yield start, end, round(start * target / length), round(end * target / length)
        start = end - overlap


def join(canvas, patch, offset, shared, feather, vertical=False):
    """Only materialize the overlap mask, never a full-size float accumulator."""
    def xy(a, b):
        return (b, a) if vertical else (a, b)

    if not shared:
        canvas.paste(patch, xy(offset, 0))
        return
    width = min(shared, feather or shared)
    skip = (shared - width) // 2
    cross = patch.width if vertical else patch.height
    length = patch.height if vertical else patch.width
    ramp = bytes(round(255 * (i + 1) / (width + 1)) for i in range(width))
    mask = Image.frombytes("L", xy(width, 1), ramp).resize(xy(width, cross), Image.Resampling.NEAREST)
    strip = patch.crop((*xy(skip, 0), *xy(skip + width, cross)))
    canvas.paste(strip, xy(offset + skip, 0), mask)
    if length > skip + width:
        rest = patch.crop((*xy(skip + width, 0), *xy(length, cross)))
        canvas.paste(rest, xy(offset + skip + width, 0))


def infer(torch, model, device, part, *, shift=None, checkpoint=None, progress=None):
    import numpy as np
    tensor = torch.from_numpy(np.array(part)).permute(2, 0, 1).unsqueeze(0).contiguous()
    if shift is None:
        result = model(tensor.to(device=device, dtype=model.dtype).div_(255))
    else:
        source = tensor.to(device=device, dtype=torch.float32).div_(255)
        result = shift.apply(source, model, checkpoint, progress)
    if tuple(result.shape) != (1, 3, part.height * model.scale, part.width * model.scale):
        raise ValueError("Unexpected upscale model output dimensions.")
    rgb = result[0].float().clamp(0, 1).mul_(255).round_().to(torch.uint8)
    return Image.fromarray(rgb.permute(1, 2, 0).contiguous().cpu().numpy())


def assemble(source, size, tile, overlap, feather, method, predict, checkpoint, *, shift=None):
    cols = list(spans(source.width, size[0], tile, overlap))
    rows = list(spans(source.height, size[1], tile, overlap))
    output = Image.new("RGB", size)
    total = len(rows) * len(cols)
    report = getattr(checkpoint, "report", None)
    previous_bottom = done = 0

    def progress(fraction):
        if report and fraction < 1:
            report((done + fraction) / total)

    for top, bottom, y0, y1 in rows:
        row = Image.new("RGB", (size[0], y1 - y0)) if len(cols) > 1 else None
        previous_right = 0
        for left, right, x0, x1 in cols:
            checkpoint()
            part = source.crop((left, top, right, bottom))
            if shift is None:
                patch = predict(part)
            else:
                patch = predict(part, shift=shift, checkpoint=checkpoint, progress=progress)
            target = (x1 - x0, y1 - y0)
            if patch.size != target:
                patch = patch.resize(target, FILTERS[method])
            if row is None:
                row = patch
            else:
                join(row, patch, x0, previous_right - x0, feather)
            previous_right = x1
            done += 1
            if report:
                report(done / total)
        join(output, row, y0, previous_bottom - y0, feather, vertical=True)
        previous_bottom = y1
    return output, total


def render(image, ref, factor=None, tile=256, overlap=32, feather=0, method="lanczos",
           release=False, precision="auto", *, checkpoint, context=None, shift=None):
    if overlap * 2 > tile:
        raise ValueError("Overlap must be at most half the tile size.")
    checkpoint()
    torch, model, device, supported = load_model(ref.path, ref.fingerprint, precision)
    try:
        if factor is None:
            factor = model.scale
        size = tuple(round(dim * factor) for dim in image.size)
        if min(size) < 1 or size[0] * size[1] > MAX_IMAGE_PIXELS:
            raise ValueError(f"{size[0]} × {size[1]} exceeds {MAX_IMAGE_PIXELS / 1e6:g} MP. "
                             "Reduce the input size or upscale factor.")
        if not supported:
            tile, overlap = max(image.size), 0
        source = image.convert("RGB")
        with torch.inference_mode():
            while True:
                try:
                    output, count = assemble(source, size, tile, overlap, feather, method,
                                             lambda part, **kw: infer(torch, model, device, part, **kw),
                                             checkpoint, shift=shift)
                    break
                except torch.cuda.OutOfMemoryError:
                    if not supported or tile <= 64:
                        raise ValueError("Not enough GPU memory for this upscale. Reduce the input size.") from None
                # Release the failed call's traceback and tensors before retrying.
                checkpoint()
                torch.cuda.empty_cache()
                tile = max(64, tile // 2)
                overlap = min(overlap, tile // 2)
        if "A" in image.getbands():
            output.putalpha(image.getchannel("A").resize(size, FILTERS[method]))
        else:
            output.putalpha(255)
        if context is not None:
            extra = {"passes": shift.passes, "fusion": shift.fusion} if shift else {}
            context.save({**extra, "source": image.size, "target": size, "scale": factor,
                          "native": model.scale, "tile": tile, "tiles": count, "overlap": overlap,
                          "precision": str(model.dtype).split(".")[-1], "device": device.type})
        return output
    finally:
        if release:
            read_model.cache_clear()
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
