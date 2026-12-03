# Ultimate SD Upscale for SpaghUI

Independent native adaptation inspired by
[ComfyUI Ultimate SD Upscale](https://github.com/ssitu/ComfyUI_UltimateSDUpscale)
and [its documented controls](https://github.com/ssitu/ComfyUI_UltimateSDUpscale/blob/main/js/docs/UltimateSDUpscale.md).
No upstream implementation is bundled and no ComfyUI server is required.
Move this folder outside nodes/ and restart SpaghUI to disable the pack.

## Connections

Connect Image, Model, Positive, Negative (when CFG differs from 1), and VAE.
The image is scaled first, then each tile goes through VAE Encode -> KSampler ->
VAE Decode. Connect the output to Preview Image or Save Image.

Supported native diffusion families: Z-Image, MOSS-Image, Qwen Image 2.1 and Krea 2.
Model, conditioning and VAE must belong to the same family. SeedVR2 uses its
dedicated upscale workflow instead. Diffusion samplers, memory budgets and
Dynamic VRAM use the application runtime.

## Controls

- Upscale by sets the final size. Set it to 1 for an already upscaled image.
- An optional local Spandrel .pth/.pt/.safetensors model performs the initial
  upscale. Browse or select a file from models/upscale_models/. The path is also
  a connectable text input. Empty uses Lanczos. For a model whose native scale
  is smaller than the requested scale, passes are repeated. Intermediate images
  never exceed the requested output size.
- Tile order: Linear, Chess (two checkerboard passes), or None (skip redraw).
- Tile width/height must be multiples of 32. Padding provides surrounding image
  context. Uniform tiles keeps the same working dimensions at the right/bottom
  edges; short images use replicated edges rather than black padding.
- Mask blur feathers the refined regions back into the canvas.
- Seam fix: None, Band Pass, Half Tile, or Half Tile + Intersections. It runs
  after the main redraw, using its own denoise, width, blur and padding.
- Tiled VAE decode enables the selected VAE's tiled decoder.
- The Seed input applies the same reproducible seed to every tile. A Seed node
  can change it per queued run.
- Processing is sequential. Image batches use SpaghUI's image sequences.
  Progress includes all redraw and seam passes; cancellation is checked within
  sampling and between tiles. Original alpha is resized and retained.

For Z-Image Turbo, start with Euler / Simple / 8 steps / CFG 1 and Denoise 0.2.
For MOSS SFT, start with Euler / Simple / 40 steps / CFG 3. Tile sizes around
512–1024 are a starting point; higher denoise changes the content more.

This adaptation uses feathered image compositing rather than ComfyUI's masked
latent inpainting implementation. It offers the main tiling and seam controls;
it does not accept ComfyUI sampler objects, custom sigma objects or simultaneous
tile batches. Band Pass is split into bounded tile-sized strips to avoid a
full-width diffusion pass on a large image.

Outputs are limited to the application's 40 megapixels and 4096 refinement
regions. No output files are written by this node; use Save Image.

## Dependencies and example

Pillow, NumPy and SpaghUI's native diffusion runtime are required. Spandrel,
PyTorch and safetensors are used only for the optional neural pre-upscale.
No additional package was needed in the current project environment.

An example is available in Workflows -> Upscale ->
Ultimate SD Upscale - Z-Image.
