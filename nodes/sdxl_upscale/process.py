"""SDXL redraw and seam passes with one matching crop per ControlNet guide."""
from dataclasses import replace
from math import ceil

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from imaging import MAX_IMAGE_PIXELS
from local_nodes import _argument
from nodes.sdxl import MIN_SIDE, MAX_SIDE, require
from nodes.ultimate_sd_upscale import NODE as BASE
from nodes.ultimate_sd_upscale.process import child_checkpoint
from nodes.ultimate_sd_upscale.tiles import composite, plan
from studio_log import log
from utility_fields import number_text


def prepare_controls(model, size, checkpoint):
    for guide in getattr(model, "controls", ()):
        checkpoint()
        image = guide.pixels()
        if image.mode != "RGB":
            image = image.convert("RGB")
        if image.size != size:
            method = Image.Resampling.NEAREST if guide.mode == "segmentation" else Image.Resampling.BILINEAR
            image = image.resize(size, method)
        yield replace(guide, image=image)


def crop_window(image, origin, size):
    x, y = origin
    width, height = size
    crop = image.crop((x, y, min(x + width, image.width), min(y + height, image.height)))
    if crop.size == size:
        return crop
    padding = ((0, height - crop.height), (0, width - crop.width), (0, 0))
    return Image.fromarray(np.pad(np.asarray(crop), padding, mode="edge"))


def window(canvas, tile, base_size, uniform):
    def axis(start, stop, extent, base):
        core = stop - start
        nominal = max(core, base) if uniform else core
        size = max(MIN_SIDE, ceil((nominal + 2 * tile.padding) / 32) * 32)
        if core > MAX_SIDE:
            raise ValueError(f"Tile exceeds the SDXL limit of {MAX_SIDE} pixels.")
        # Restrict context independently on each axis, keeping the entire redraw or seam.
        size = min(size, MAX_SIDE)
        margin = min(tile.padding, (size - core) // 2)
        return max(0, min(start - margin, extent - size)), size

    left, top, right, bottom = tile.rect
    x, width = axis(left, right, canvas.width, base_size[0])
    y, height = axis(top, bottom, canvas.height, base_size[1])
    mask = Image.new("L", (width, height))
    ImageDraw.Draw(mask).rectangle((left - x, top - y, right - x - 1, bottom - y - 1), fill=255)
    if tile.blur:
        mask = mask.filter(ImageFilter.GaussianBlur(tile.blur))
    return (x, y), mask


def upscale(image, model, positive, negative, vae, upscale_by, seed, steps, cfg,
            sampler_name, scheduler, denoise, upscale_model, mode_type, tile_width,
            tile_height, mask_blur, tile_padding, seam_fix_mode, seam_fix_denoise,
            seam_fix_width, seam_fix_mask_blur, seam_fix_padding, force_uniform_tiles,
            tiled_decode, *, checkpoint):
    from diffusion import qwen_runtime
    from nodes.ultimate_sd_upscale.upscaler import neural_upscale

    if tile_width % 32 or tile_height % 32:
        raise ValueError("Tile width and height must be multiples of 32.")
    size = tuple(max(1, round(n * upscale_by)) for n in image.size)
    if size[0] * size[1] > MAX_IMAGE_PIXELS:
        raise ValueError("Output exceeds 40 megapixels. Reduce Upscale by.")
    jobs = plan(size, tile_width, tile_height, mode_type, tile_padding, mask_blur, denoise,
                seam_fix_mode, seam_fix_width, seam_fix_padding, seam_fix_mask_blur, seam_fix_denoise)
    if len(jobs) > 4096:
        raise ValueError("The plan exceeds 4096 tiles. Increase tile dimensions.")
    checkpoint()
    if jobs:
        model, vae = require(model, "diffusion_model"), require(vae, "vae")
    if upscale_model.strip():
        canvas = neural_upscale(image, size, upscale_model, child_checkpoint(checkpoint, 0, .05))
    else:
        canvas = image.convert("RGB").resize(size, Image.Resampling.LANCZOS)
    if jobs:
        controls = tuple(prepare_controls(model, size, checkpoint))
        positive = positive()
        negative = negative() if cfg != 1 and negative else None
        runtime = qwen_runtime()
        for index, tile in enumerate(jobs):
            checkpoint()
            check = child_checkpoint(checkpoint, .05 + .95 * index / len(jobs), .95 / len(jobs))
            log.info("SDXL Upscale · %s %d/%d · %s", tile.phase, index + 1, len(jobs), tile.rect)
            origin, mask = window(canvas, tile, (tile_width, tile_height), force_uniform_tiles)
            crop = crop_window(canvas, origin, mask.size)
            current = model
            if controls:
                cropped = tuple(replace(g, image=crop_window(g.image, origin, mask.size)) for g in controls)
                current = replace(model, controls=cropped, guides_aligned=True)
            latent = runtime.encode_image(vae, crop, child_checkpoint(check, 0, .1))
            check.report(.1)
            refined = runtime.sample(current, positive, negative, latent, seed, cfg,
                                     child_checkpoint(check, .1, .75), steps=steps,
                                     sampler_name=sampler_name, scheduler=scheduler, denoise=tile.denoise)
            result = runtime.decode(vae, refined, child_checkpoint(check, .85, .15), tiled=tiled_decode)
            if result.size != mask.size:
                raise ValueError("The VAE changed the tile dimensions.")
            composite(canvas, result, mask, origin)
            check.report(1)
    if "A" in image.getbands():
        canvas.putalpha(image.getchannel("A").resize(size, Image.Resampling.LANCZOS))
    checkpoint()
    if report := getattr(checkpoint, "report", None):
        report(1)
    return canvas


def process(params, *linked, checkpoint):
    # Keep the original socket names and the utility node's linked-value precedence.
    values = dict(zip((key for key, _ in BASE.ports), linked, strict=True))
    for key, field in BASE.fields.items():
        value = values.get(key)
        if value is None:
            value = params.get(key, field["default"])
        elif field["kind"] == "text" and type(value) in (int, float):
            value = number_text(value)
        values[key] = _argument(field, value)
    return {"out": upscale(**values, checkpoint=checkpoint)}


NODE = replace(BASE, name="SDXL · ControlNet Upscale", process=process,
               description="Refine an image in SDXL tiles, with optional Apply ControlNet guides. "
                           "Each guide follows the corresponding redraw or seam, including padded edges. "
                           "Set Upscale by to 1 to refine at the current size.")
