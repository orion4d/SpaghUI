# Technical references

Independent PyTorch implementation of the published architecture and tensor conventions. No external inference engine imported or model weights bundled.

- Ideogram 4.6 reference: https://github.com/ideogram-oss/ideogram4.6/tree/8d4685de27e2ba222dee8c757842c923f4cbb67d (Apache-2.0 code).
- ComfyUI checkpoint layout comparison: https://github.com/Comfy-Org/ComfyUI/tree/30764800f2e3f7459de852f2e9230c7beae1b386 (not incorporated as a dependency).
- Model terms: https://github.com/ideogram-oss/ideogram4.6/blob/main/model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL
- Official checkpoint listing: https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy

P1 DEV: latent_norm.py contains the published numerical statistics from Ideogram Inc. (Apache-2.0; license in the upstream repository and SpaghUI licenses/Apache-2.0.txt). Inference is native PyTorch. This native local inference integration does not include Hive or a replacement runtime moderation service. It does not alter model weights or protections embedded in them. Ideogram documents additional runtime safeguards and expects equivalent or stronger filters when serving or redistributing the model. This implementation alone is not a supported hosted deployment configuration; users and distributors must evaluate and comply with the applicable model terms and safety requirements. No weights are distributed. See the model agreement and safety requirements before deployment.

- Safety: https://github.com/ideogram-oss/ideogram4.6/blob/8d4685de27e2ba222dee8c757842c923f4cbb67d/docs/safety.md

DEV 0.0.6: Snapback implements the published difference-based restoration method (see `src/ideogram4/snapback.py` in the pinned Apache-2.0 reference); independent implementation with explicit canvas handling and optional mask. The Flux 2 VAE tiling fallback uses overlapping tiles and CPU accumulation; its tile-local normalization and attention are not numerically equivalent to full-frame inference.

DEV 0.0.8: Native local Magic Prompt generation reuses SpaghUI's existing Qwen3-VL vision tower and KV-cache-capable language blocks; no ComfyUI source or inference runtime is imported. The workflow (two-stage T2I, one-stage edit) and caption schemas are documented in the Apache-2.0 reference `src/ideogram4/lora_magic_prompt.py`. The built-in system prompts are independently worded schema instructions, not the verbatim training prompts. The official `magic_prompt_lora/system_prompts.json` can be placed beside the separately acquired LoRA to use the exact trained prompts. Weights and prompt assets subject to repository access controls are not distributed here.

DEV 0.0.9: Header-only adapter diagnostic; independent text LoRA alpha handling, bounded in-memory caption caching, and support for the published split-Q/K/V Diffusers projection naming convention in model-only adapters. Split adapters are mapped to contiguous output row slices of the native fused projection using the existing SpaghUI LoRA residual engine. No external inference runtime is imported. The existing direct T2I inference implementation is unchanged.

DEV 0.0.11: The default Magic Prompt text assets now reproduce the published Ideogram training prompts, as identified in ComfyUI's pinned `comfy_extras/nodes_ideogram4.py` (MAGIC_PROMPT_T2I_BRIEF, MAGIC_PROMPT_T2I_CAPTION, MAGIC_PROMPT_EDIT). Ideogram's official model card explicitly licenses the system prompts under Apache-2.0: https://huggingface.co/ideogram-ai/Ideogram-4.6-dev . The gated official sidecar could not be independently retrieved for bytewise comparison; a user-supplied official sidecar still takes priority. Only the prompt text assets are reproduced, not the ComfyUI implementation. JSON extraction and native inference remain independent.
