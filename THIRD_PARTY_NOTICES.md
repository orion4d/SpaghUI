# Third-party notices

SpaghUI's application code is under the root MIT licence. Existing notices and
licences in bundled third-party files continue to apply to those files.

- Orion4D adapted extensions: nodes/ORION4D_EXTENSIONS_LICENSE.txt (MIT).
- MaskPro editor adapted from Orion4D_maskpro by Philippe Joye (MIT).
  See nodes/orion4d_maskpro/LICENSE.
- Paper.js core by Jürg Lehni and Jonathan Puckey (MIT).
  See nodes/orion4d_maskpro/web/vendor/paper/LICENSE.txt.
- FIBO 2.0 uses a subset of DejaVu Sans for text layout.
  See [the bundled font licence](spaghui_app/diffusion/fibo2/fonts/LICENSE-DejaVu.txt).
- Kandinsky ImageSR 2.0 by kandinskylab and gen-ai-team (MIT).
  The 4B transformer, calibration and tiling in nodes/kandinsky_imagesr are
  adapted from [Kandinsky Lab](https://github.com/kandinskylab/kandinsky-image-sr/tree/f8119222e190be41486adda7c5153751c198ff39).
  [Model configs](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0/tree/8282a763d733ca85c05ec239f0b8056b8248c0bd)
  are bundled without weights. See [the licence](licenses/kandinsky-image-sr.txt).
- Secret Agent nodes: nodes/SECRET_AGENT_LICENSE.txt (MIT).
- BiRefNet offline implementation: ZhengPeng and contributors, MIT.
  Source: https://github.com/ZhengPeng7/BiRefNet
  Licence: nodes/birefnet/vendor/LICENSE. Adapted for local SpaghUI inference.
- MOSS implementation: OpenMOSS contributors, Apache-2.0.
  Source: https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT
  Licence: nodes/image_models/vendor/LICENSE-MOSS.
  Adapted to SpaghUI component loading and inference.
- Qwen configuration/tokenizer assets: Qwen / Alibaba contributors, Apache-2.0.
  Sources: https://huggingface.co/Qwen/Qwen3-4B,
  https://huggingface.co/Qwen/Qwen-Image-2.1 and
  https://huggingface.co/Qwen/Qwen3.5-9B.
  Apache-2.0 text: licenses/Apache-2.0.txt.
- FLUX.2 Klein 4B configuration assets: Black Forest Labs, Apache-2.0.
  Source: https://huggingface.co/black-forest-labs/FLUX.2-klein-4B.
- Ultimate SD Upscale: independent SpaghUI implementation inspired by the documented
  controls of https://github.com/ssitu/ComfyUI_UltimateSDUpscale.
  No upstream implementation is bundled.

Python packages are installed separately by pip and retain their own licences.
No Python interpreter, Python package wheels, model weights, user-installed fonts,
FFmpeg, Tesseract or Ollama binaries are redistributed in the ZIP.
The root MIT licence does not relicense third-party model weights.
