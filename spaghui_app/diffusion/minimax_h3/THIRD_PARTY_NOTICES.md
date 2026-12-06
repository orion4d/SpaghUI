# MiniMax H3 architecture references

The native SpaghUI H3 adapter uses public architecture and checkpoint specifications.

- MiniMax-AI / MiniMax-H3: https://github.com/MiniMax-AI/MiniMax-H3
  (audio/video VAE and audiovisual model architecture).
- Qwen3-VL-32B-Instruct: https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct
  (language and vision configuration; Apache-2.0).
- Hugging Face Transformers: https://github.com/huggingface/transformers
  (Qwen3-VL architecture reference; Apache-2.0).
- NVIDIA BigVGAN: https://github.com/NVIDIA/BigVGAN
  (audio decoder architecture reference; MIT).
- Comfy Kitchen: https://github.com/Comfy-Org/comfy-kitchen
  (installed dependency, not bundled; kernel and quantization API).
- ComfyUI: https://github.com/Comfy-Org/ComfyUI
  (checkpoint format and workflow interoperability reference; not a runtime dependency).

Existing source-file notices continue to apply. The repository's Apache-2.0
license text is in `licenses/Apache-2.0.txt`. Model checkpoints and third-party
packages are obtained separately and retain their own licenses.
