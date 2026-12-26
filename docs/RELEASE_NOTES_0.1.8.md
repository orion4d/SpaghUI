# SpaghUI 0.1.8

## Find the right model from a workflow

Open a workflow to check which model files are missing. On a supported
loader, choose **Get models…**, select a checkpoint and confirm where to
save it. Apply the downloaded file to the loader. Opening a workflow alone
never starts a download.

- **MaskPro → AI** opens the catalogue for the selected engine. **Ollama**
  can pull a model by tag through your local server.
- Shared model folders refresh the editor's lists when they change. Adding
  a LoRA to an empty stack creates its first row. Replacing a LoRA clears
  the previous model's trigger text.
- The upscaler catalogue includes NMKD Siax, Real-ESRGAN, UltraSharp and
  OmniSR. **Upscale PyTorch (Legacy)** also recognizes `.pt` and `.safetensors`.

## Generate, restore and measure depth

- **ERNIE-Image Base and Turbo** add text-to-image workflows with Dynamic
  VRAM and an optional Prompt Enhancer. Thanks to
  [@tritant](https://github.com/tritant) for [#37](https://github.com/orion4d/SpaghUI/pull/37).
- **Kandinsky ImageSR 2.0 BF16** restores images at 1× or enlarges them at
  2× and 4×. Try the comparison workflow with separate diffusion and VAE
  loaders. Existing workflows with inline model paths convert on opening.
- **Depth Anything V2, V3 and Video** accept a file selected with **Browse…**
  or a path entered manually. Each family remembers its last folder.
  Larger checkpoints are available alongside Small. The image catalogue
  also includes metric depth models.
- **BiRefNet Lite and Full** share inference code and keep their existing
  checkpoint formats.

## Editor and reliability

- **Preview Image** keeps the last render when an editor requests its inputs.
- **MetaPrompt** and **MetaPrompt Ollama** share a list editor. The Ollama
  version retains its model controls and presets.
- **Secret Agent** gives more precise feedback on unreadable images,
  incomplete audio transmissions and malformed input.
- The server and browser editor now separate graph editing, execution,
  caching and previews into smaller modules. Automated checks exercise
  the CPU installation, Python code, JavaScript and example workflows in Chromium.
- The release builder checks tokenizer files for personal paths and rejects
  tracked files covered by the project's ignore rules.

## Install or update

**Existing installations.** Back up your workflows and MaskPro projects.
In **Settings → Updates**, choose **GitHub Releases** for a specific version,
**Repository** to follow `main`, or **Choose local ZIP** for a downloaded
release archive. **Previous installations** lists available backups.
The pinned Python dependencies are unchanged from 0.1.7.

**Windows x64.** Download **SpaghUI-0.1.8-Windows-x64.zip** and
**SpaghUI-0.1.8-SHA256SUMS.txt**. Check the ZIP's SHA-256 against the text
file. Extract the archive into a new writable folder, run **installer_windows.bat**
and then **lancer_windows.bat**. Use the Windows x64 ZIP for in-app updates
because it includes the release manifest. Model weights are separate.

[Windows installation](https://github.com/orion4d/SpaghUI/blob/0.1.8/README.md#install-on-windows) · [Linux installation](https://github.com/orion4d/SpaghUI/blob/0.1.8/README.md#install-on-linux) · [Updates and rollback](https://github.com/orion4d/SpaghUI/blob/0.1.8/docs/UPDATES.md)
