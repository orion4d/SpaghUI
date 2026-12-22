# SpaghUI 0.1.7

## Image editing and generation

- **MaskPro** now supports SAM 3.1 text prompts and interactive selection.
  Drag points and rectangles, resize a box by its handles or right-click a
  point or outline to remove it. Auto preview shows the mask before you apply it.
- **FIBO 2.0 Dev and Edit Turbo** add text-to-image and reference editing.
  Four example workflows support BF16 and INT8 ConvRot. Both formats need a
  CUDA GPU with BF16 support.
- **SDXL and ControlNet Union** include seven example workflows. **Depth Anything**,
  **SAM 3.1** and **SegFormer** add depth maps, segmentation and video tracking.
- **PyTorch upscaling** gains a separate model loader, tiled resizing and
  Pixel Shift with a before-and-after comparison.

## Video, performance and automation

- **RIFE** interpolates video frames while preserving playback speed.
- **MiniMax H3** frees its input tensor after the first transformer block.
  Dynamic VRAM releases temporary weights under memory pressure.
  Krea 2 Turbo inference is faster with INT8 and INT4 ConvRot.
- **MCP Live** lets a local assistant inspect, edit and run open workflows.
  **Ollama Generate** adds a Thinking control and reports empty answers.
- Fixed a cache issue that could mix results across Boolean Switch branches.

Thanks to [@tritant](https://github.com/tritant) for the model integrations,
Linux support, MCP Live, performance improvements and bug reports.

## Install

On Windows x64, clone the repository or extract **SpaghUI-0.1.7-Windows-x64.zip**
into a new writable folder. Run **installer_windows.bat**, then **lancer_windows.bat**.
The installer creates a virtual environment and installs Python dependencies.
Model weights are separate. Use **Models** to select the files you need.

On Linux, follow the [Linux installation guide](https://github.com/orion4d/SpaghUI/blob/v0.1.7/README.md#install-on-linux).
Back up your workflows and `data/maskpro/projects/` before moving to a new installation.
