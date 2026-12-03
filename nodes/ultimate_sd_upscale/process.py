"""Native tiled img2img with context, feathering and optional seam passes."""
from PIL import Image

from imaging import MAX_IMAGE_PIXELS
from studio_log import log
from .tiles import plan, window, composite


def child_checkpoint(checkpoint, start, span):
    def check():
        checkpoint()
    def report(value):
        checkpoint()
        if callback := getattr(checkpoint, "report", None):
            callback(start + span * max(0, min(1, value)))
    check.report = report
    return check


def upscale(image, model, positive, negative, vae, upscale_by, seed, steps, cfg,
            sampler_name, scheduler, denoise, upscale_model, mode_type, tile_width,
            tile_height, mask_blur, tile_padding, seam_fix_mode, seam_fix_denoise,
            seam_fix_width, seam_fix_mask_blur, seam_fix_padding, force_uniform_tiles,
            tiled_decode, *, checkpoint):
    from diffusion import qwen_runtime
    from diffusion.values import component
    from .upscaler import neural_upscale

    tile_width, tile_height = int(tile_width), int(tile_height)
    if tile_width % 32 or tile_height % 32:
        raise ValueError("Tile width and height must be multiples of 32.")
    if mode_type not in {"linear", "chess", "none"} or seam_fix_mode not in {"none", "band", "half", "half_intersections"}:
        raise ValueError("Choose a valid tile order and seam fix mode.")
    size = (max(1, round(image.width * upscale_by)), max(1, round(image.height * upscale_by)))
    if size[0] * size[1] > MAX_IMAGE_PIXELS:
        raise ValueError("Output exceeds 40 megapixels. Reduce Upscale by.")
    jobs = plan(size, tile_width, tile_height, mode_type, int(tile_padding), int(mask_blur), denoise,
                seam_fix_mode, int(seam_fix_width), int(seam_fix_padding), int(seam_fix_mask_blur), seam_fix_denoise)
    if len(jobs) > 4096:
        raise ValueError("The plan exceeds 4096 tiles. Increase tile dimensions.")
    checkpoint()
    alpha = image.getchannel("A").resize(size, Image.Resampling.LANCZOS) if "A" in image.getbands() else None
    if upscale_model.strip():
        canvas = neural_upscale(image, size, upscale_model, child_checkpoint(checkpoint, 0, .05))
    else:
        canvas = image.convert("RGB").resize(size, Image.Resampling.LANCZOS)
    if jobs:
        model, vae = component(model, "diffusion_model"), component(vae, "vae")
        if model.family == "seedvr2":
            raise ValueError("Use SeedVR2's dedicated conditioning and tiled upscale workflow for this model.")
        if model.family != vae.family:
            raise ValueError("Choose a VAE matching the diffusion model family.")
        positive = positive()
        negative = negative() if cfg != 1 else None
        runtime = qwen_runtime()
        log.info("Ultimate SD Upscale · %d × %d · %d tile(s) · %s · seams %s",
                 *size, len(jobs), mode_type, seam_fix_mode)
        for index, tile in enumerate(jobs):
            checkpoint()
            check = child_checkpoint(checkpoint, .05 + .95 * index / len(jobs), .95 / len(jobs))
            log.info("Ultimate SD Upscale · %s %d/%d · %s", tile.phase, index + 1, len(jobs), tile.rect)
            crop, mask, origin = window(canvas, tile, (tile_width, tile_height), force_uniform_tiles)
            latent = runtime.encode_image(vae, crop, child_checkpoint(check, 0, .1))
            check.report(.1)
            refined = runtime.sample(model, positive, negative, latent, seed, cfg,
                                     child_checkpoint(check, .1, .75), steps=steps,
                                     sampler_name=sampler_name, scheduler=scheduler, denoise=tile.denoise)
            result = runtime.decode(vae, refined, child_checkpoint(check, .85, .15), tiled=tiled_decode)
            if result.size != crop.size:
                raise ValueError("The VAE changed the tile dimensions.")
            composite(canvas, result, mask, origin)
            check.report(1)
    if alpha is not None:
        canvas.putalpha(alpha)
    checkpoint()
    if report := getattr(checkpoint, "report", None):
        report(1)
    return canvas
