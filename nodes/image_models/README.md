# Local image models for SpaghUI

Autonomous node pack. Move this folder outside `nodes/` and restart to disable it.
The pack owns its Python implementation, web controls, configuration and tokenizer
assets. It uses the installed Diffusers / Transformers / comfy-kitchen libraries;
it does not require a running ComfyUI server.

## Nodes

- **Text Encode FLUX.2 Klein** replaces the all-in-one Klein Generate / Edit node.
  Connect Load Text Encoder, then Positive and Negative to KSampler. Klein 4B
  uses Qwen3 4B; Klein 9B uses Qwen3 8B. Start with Euler / Simple / 4 steps /
  CFG 1. Connect **FLUX.2 Empty Latent** for text-to-image at the desired size.
  For Edit, connect a FLUX.2 VAE and reference images: image inputs grow on
  connection, up to 16. The first image sets the empty latent size, aligned to
  16 pixels; control its resolution upstream. The node has no resolution field.
  Feed its Latent output into KSampler, then use VAE Decode with flux2-vae.
  The FLUX.2 VAE uses 128 packed latent channels and batch-norm normalization.
  VAE Encode plus KSampler Denoise below 1 also supports ordinary img2img.
  The three examples are under Workflows -> FLUX.2 Klein: 4B and 9B Text to
  Image, and 9B Edit. They select local models and use the loader memory controls.
- **Text Encode Qwen Image 2.1** replaces the all-in-one Qwen Generate / Edit node.
  Connect Load Text Encoder and optionally Load VAE. Positive, Negative and Latent
  feed KSampler; its output feeds Qwen VAE Decode. Turbo: Euler / Turbo / 8 steps /
  CFG 1. Standard: start around 28 steps / CFG 4 with its matching checkpoint.
  Image inputs grow automatically on connection, up to 16. Images retain their
  input resolution, rounded to the nearest multiple of 32; the first reference
  sets the empty latent size. Use Resize or Scale Image to Total Pixels upstream
  to control size. There is no resolution field. With no references the latent
  defaults to 1024 x 1024; a separate Empty Latent can override it. The VAE adds
  spatial reference latents; without it the vision encoder still reads the images.
  Prompt/reference conditioning is cached on the CPU for repeated seeds.
  KSampler controls remain available, including samplers, schedules and denoise.
- **Z-Image** and **MOSS-Image** use the separate loaders, encoders, VAE nodes
  and KSampler. Their former all-in-one Generate nodes are removed.

Klein widths and heights must be multiples of 16; Qwen uses multiples of 32.
Both use KSampler, Preview Image, Image Comparer and Save Image.

## Z-Image with separate components and KSampler

The pack also registers a Z-Image backend for the existing Load Diffusion Model,
Load Text Encoder, Qwen Text Encode, Qwen Empty Latent, Qwen VAE Encode/Decode,
and KSampler nodes. The existing Qwen-named nodes select their behavior from the
connected component. Qwen3 4B mixed FP8/NVFP4 is supported; Qwen3-VL stays on the
Krea/Qwen path.

For Turbo use Euler / Simple / 8 steps / CFG 1. The legacy Qwen-specific Turbo
scheduler setting is mapped to Simple for Z-Image. Other KSampler samplers and
schedulers remain selectable. For img2img, connect Load Image -> VAE Encode
(with ae.safetensors) -> KSampler, set Denoise below 1, then VAE Decode -> Preview
or Save Image. Denoise 0 forwards the encoded latent unchanged. The AE VAE uses
RGB and 16 latent channels with its own shift/scaling; Qwen 2.1 latents cannot
be substituted. Dynamic VRAM and the loader budgets apply to these components.

Two examples are in workflow/Z-Image/: Z-Image Turbo - KSampler and
Z-Image Turbo - img2img. Removing this pack and restarting also unregisters its
modular backend; no Z-Image implementation is copied into the application core.
The small diffusion.extensions registry lets another pack register a backend
with checkpoint detection and encode/sample/VAE operations.

## MOSS-Image with KSampler

Load the SFT/Base diffusion checkpoint, Qwen3.5 9B text encoder and FLUX.2 VAE.
The existing Qwen Text Encode, Qwen VAE Encode/Decode and Empty Latent nodes
recognize these components. The local INT8 ConvRot DiT and W4A8 encoder work
without expanding all weights to floating point. Use Browse for components
stored under models/unet/ or models/clip/.

For SFT start with Euler / Simple / 40 steps / CFG 3 and an encoded empty
negative prompt. Simple uses the official MOSS shifted, nearest-grid schedule;
the negative branch skips block 22 as in the reference pipeline. Other sampler
and scheduler choices remain available. Img2img uses VAE Encode and Denoise
below 1. The FLUX.2 VAE has 128 packed latent channels and its own batch-norm
normalization, distinct from Z-Image's AE.

Examples are in Workflows -> MOSS-Image: MOSS-Image SFT - KSampler and
MOSS-Image SFT - img2img. Removing this pack disables both modular backends.

## Components

The component loaders select local model, text encoder and VAE files independently
under the project root `models/`, including a Windows junction. Browse accepts
an absolute file path. No weights are downloaded or written into the models
directory.

Klein 4B and Z-Image use Qwen3 4B; Klein 9B uses Qwen3 8B. Qwen 2.1 uses its
Qwen3-VL 8B encoder and Qwen 2.1 VAE. MOSS uses Qwen3.5 9B and the small FLUX.2 VAE.
The local mixed FP8/NVFP4 encoders, INT8 ConvRot weights and W4A8 projections
are loaded without expanding the entire checkpoint into floating-point weights.
NVFP4 projections are dequantized per matrix for GPUs without FP4 tensor cores.

Klein and Qwen's modular encoders and KSampler use the loader's **Dynamic VRAM**,
VRAM and RAM budgets. The image-aware text encoder is released before sampling; reference
latents and reusable conditioning stay on the CPU. Sampling reserves space for
expanded reference KV tokens and the larger first-step activations. Unused CUDA
allocator blocks are released at phase changes and under pressure so Windows
does not page an otherwise fitting model into shared GPU memory. Parked dynamic
components keep CPU backing for the next operation. These changes do not alter
the attention kernels, precision, image dimensions or sampling schedule. Local generation requires
CUDA. Encoding, sampling, VAE operations, progress and cancellation use the job system.

## Sources

- https://huggingface.co/black-forest-labs/FLUX.2-klein-4B
- https://huggingface.co/black-forest-labs/FLUX.2-klein-9B
- https://huggingface.co/Qwen/Qwen-Image-2.1
- https://huggingface.co/Tongyi-MAI/Z-Image-Turbo
- https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT

The official MOSS pipeline is bundled under `vendor/` with its Apache-2.0
license. A step callback was added for progress and cancellation, and activation dtype
selection was adapted to packed checkpoints. Component
configuration and tokenizer assets come from the repositories above and
Qwen/Qwen3-4B, Qwen/Qwen3-8B, Qwen/Qwen3-VL-8B-Instruct.
