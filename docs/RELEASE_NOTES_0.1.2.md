# SpaghUI 0.1.2 — first public Windows release

Standalone local node editor for image processing, composition, prompt creation,
background removal, upscaling and generative image workflows.

- Visual workflows, groups, clusters, typed sockets and optional grid snapping.
- Multiple installations can run together: the launcher automatically selects
  a free port, remembers it, and reconnects to the matching project.
- Job queue with progress, previews, batch execution and image comparison.
- Local diffusion through KSampler: Qwen Image 2.1, Krea 2, FLUX.2 Klein 4B/9B,
  Z-Image, MOSS-Image and SeedVR2.
- Dynamic-reference Qwen/Klein Edit conditioning and Dynamic VRAM.
- BiRefNet, Ollama tools, Ultimate SD Upscale, MetaPrompt, TextMakerPro and layer tools.
- Settings updates from Git or published ZIPs, previous-version selection and restart.
- A single requirements.txt and dependency installation in the existing venv.
- Version tags produce permanent release ZIPs with checksums through GitHub Actions.
- Source code under MIT, with third-party notices preserved.

## Download and install

Download SpaghUI-0.1.2-Windows-x64.zip, extract it, install Python 3.13 x64,
run installer_windows.bat, then lancer_windows.bat.
See INSTALLATION.md for CPU, CUDA and optional external programs.

The ZIP contains application source, required web/tokenizer assets and cleaned
example workflows. It excludes environments, model weights, caches, personal
images, saved creations, prompt collections, machine settings and development work.
Model weights are separate downloads.

This is an early release. Windows x64 / Python 3.13 is the reference platform.
