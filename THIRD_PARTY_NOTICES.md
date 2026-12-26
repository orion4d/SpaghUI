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

## Component notices

- [Wan 2.2](https://github.com/Wan-Video/Wan2.2), copyright 2024–2025
  The Alibaba Wan Team Authors. The [SpaghUI adaptation](spaghui_app/diffusion/wan22)
  changes memory management, frame processing and local weight loading.
  The UMT5 encoder also draws on [Transformers T5](https://github.com/huggingface/transformers/tree/main/src/transformers/models/t5).
  See the [Apache-2.0 licence](licenses/Apache-2.0.txt).
- [Ideogram 4.6 technical references](spaghui_app/diffusion/ideogram46/THIRD_PARTY_NOTICES.md)
- [LTX-2.5 source and checkpoint notices](spaghui_app/diffusion/ltx25/THIRD_PARTY_NOTICES.md)
- [MiniMax H3 architecture references](spaghui_app/diffusion/minimax_h3/THIRD_PARTY_NOTICES.md)

## Model and asset references

- The CLIP vocabularies bundled with SAM 3.1 and SDXL are © 2021 OpenAI.
  See the MIT notices for [SAM](nodes/sam31/tokenizer.py) and [SDXL](nodes/sdxl/text.py).
  The [SAM checkpoints](spaghui_app/model_catalog/sam31.json) have
  [separate terms from Meta](https://github.com/facebookresearch/sam3).
- RIFE frame interpolation follows the [Practical-RIFE](https://github.com/hzwer/Practical-RIFE)
  model family. See the [RIFE catalogue](spaghui_app/model_catalog/rife.json).
- For [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2)
  and [Video Depth Anything](https://github.com/DepthAnything/Video-Depth-Anything),
  the authors list Small under Apache-2.0 and Base and Large under CC BY-NC 4.0.
  Check the specific weights before commercial use. For
  [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3),
  terms also depend on the variant. See the [image](spaghui_app/model_catalog/depth_anything.json)
  and [video](spaghui_app/model_catalog/video_depth_anything.json) catalogues.
- The LTX-2.5 and Wan 2.2 integrations use separate model files. See the
  [LTX-2.5](spaghui_app/model_catalog/ltx25.json) and
  [Wan 2.2](spaghui_app/model_catalog/wan.json) catalogues for sources
  and terms by checkpoint.

Python packages are installed separately by pip and retain their own licences.
No Python interpreter, Python package wheels, model weights, user-installed fonts,
FFmpeg, Tesseract or Ollama binaries are redistributed in the ZIP.
The root MIT licence does not relicense third-party model weights.
