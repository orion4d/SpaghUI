# Local models

Model weights are not included in the repository or release ZIP.
Install only the models you need and follow each model publisher's licence.

Open **Models** in the toolbar to browse the built-in catalogue, review missing
files in **Current workflow**, or download a compatible bundle. Use **Settings →
Model directories** to point SpaghUI to an existing shared library. See the
[catalogue guide](../spaghui_app/model_catalog/README.md) for details.

For manual installation, place files in these folders inside SpaghUI.

- models/diffusion_models — diffusion checkpoints for Qwen, Krea, Klein, Z-Image, MOSS and SeedVR2.
- models/text_encoders — corresponding text encoders.
- models/clip — alternative text encoder location, also selectable with Browse.
- models/vae — matching VAEs.
- models/loras — LoRA files.
- models/upscale_models — Spandrel image upscalers.
- models/BiRefNet — BiRefNet Safetensors checkpoints.

The model selectors accept local files through Browse. Workflows include example
filenames, so select your own matching checkpoints before running.

Examples:
- Klein 4B: Klein 4B diffusion + Qwen3 4B encoder + FLUX.2 VAE.
- Klein 9B: Klein 9B diffusion + Qwen3 8B encoder + FLUX.2 VAE.
- Qwen Image 2.1: Qwen Image 2.1 diffusion + Qwen3-VL 8B encoder + Qwen 2.1 VAE.
- Z-Image: Z-Image diffusion + Qwen3 4B encoder + ae VAE.
- MOSS: MOSS diffusion + Qwen3.5 encoder + compatible FLUX.2 VAE.
- SeedVR2: SeedVR2 7B diffusion + SeedVR2 EMA VAE.
- BiRefNet: https://huggingface.co/1038lab/BiRefNet/tree/main

Configuration and tokenizer files bundled under assets are needed at runtime.
They are distinct from the large model weights and remain in the release.
No model weights are downloaded automatically by the installer.
