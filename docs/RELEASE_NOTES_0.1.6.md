# SpaghUI 0.1.6

## Model Manager and media imports

Thanks to [@tritant](https://github.com/tritant) for both contributions.

- [Native Model Manager](https://github.com/orion4d/SpaghUI/pull/24) — Open **Models**
  to browse 135 files in 12 families, check an existing workflow for missing models
  and select compatible variants. Download to a local or shared library, monitor
  progress, pause and resume transfers, or review installed files. The catalogue
  works offline. Downloads start only when requested.
- [Remembered media folders](https://github.com/orion4d/SpaghUI/pull/25) — The
  native picker remembers a separate location for images, audio and video across
  restarts. Browser uploads remain available.

## Editing and generation

- Open MaskPro from the **Load Image** context menu. Edit masks with brushes,
  selections, vector paths and optional BiRefNet cutout. Output wires stay aligned
  while the preview loads. [Issue #23](https://github.com/orion4d/SpaghUI/issues/23)
- Use the new Wan 2.2, RelayVSR, LTX-2.5 and Ideogram 4.6 examples. MiniMax H3
  adds motion context, masked sampling and faster segmented decoding.
- Right-click nodes for common actions, follow progress in the status bar and
  browse batches in full screen. Shared model paths survive restarts.

## Windows installation

Clone the repository or extract **SpaghUI-0.1.6-Windows-x64.zip** into a new
folder. Run **installer_windows.bat**, then **lancer_windows.bat**.
The ZIP contains the application, example workflows and MetaPrompt lists.
Python dependencies are installed separately by the installer. Model weights
are optional downloads. Back up `data/maskpro/projects/` with your workflows
when moving editable masks to another installation.

[Installation guide](https://github.com/orion4d/SpaghUI/blob/main/INSTALLATION.md)
