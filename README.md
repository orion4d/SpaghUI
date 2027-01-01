# SpaghUI · 0.2.0-dev

<img width="2536" height="1300" alt="image" src="https://github.com/user-attachments/assets/e92cda1c-8145-4840-b02e-17090445ad7e" />

SpaghUI is a standalone node editor for image, video and audio workflows. The
JavaScript interface runs in your browser, and the Python server executes
workflows locally. TensorRT is optional.

[Install on Windows](#install-on-windows) · [Install on Linux](#install-on-linux) · [Try an upscale workflow](#using-pytorch-upscale-models) · [Set up MCP Live](docs/MCP.md) · [Releases](https://github.com/orion4d/SpaghUI/releases)

## New in 0.2.0

Follow `main` to try the development version. The latest stable release is
[SpaghUI 0.1.9](https://github.com/orion4d/SpaghUI/releases/tag/0.1.9).

- **[Community chat](#community-chat)** connects to #spaghui on Libera.Chat
  from the toolbar, with an online member list and an unread message count.
- **Load Audio** now accepts up to 64 million decoded samples across all
  channels, twice the previous limit. That covers about 11 min 06 s of
  stereo audio at 48 kHz.
- **Audio to Base64**, **Save Text File** and **Base64 to Audio** now handle
  longer recordings with less memory. The PCM16 WAV preserves the original
  sample rate and channel count.

## New in 0.1.9

[Release notes](docs/RELEASE_NOTES_0.1.9.md) · [Windows x64 ZIP and SHA-256 checksum](https://github.com/orion4d/SpaghUI/releases/tag/0.1.9)

- **Windows HTTPS** now uses native certificate validation for the custom node
  registry, pack installation, model downloads and updates. If an older ZIP
  installation reports an expired certificate, download the release ZIP in
  your browser, verify its checksum and use **Settings → Updates → Choose local ZIP**.
- **[Custom node submissions](#submitting-a-workflow)** can now await queue
  acceptance and get the job ID. A late queue response preserves edits made
  after submission. Thanks to [@tritant](https://github.com/tritant) for
  reporting [#39](https://github.com/orion4d/SpaghUI/issues/39).
- **[MaskPro](#maskpro) and [SAM 3.1 Interactive](#segmentation)** now use
  [`submitWorkflow()`](#submitting-a-workflow) when you request a run. The editor
  closes once the queue accepts the job. If submission fails, the editor stays
  open and shows the reason so you can retry without losing your edits.
- **[Krea 2 FP8 and FP8 Scaled](#krea-2-fp8-and-fp8-scaled)** checkpoints for
  Turbo and Raw work with the existing KSampler workflow. Thanks to [@tritant](https://github.com/tritant)
  for [#38](https://github.com/orion4d/SpaghUI/pull/38).
  SpaghUI falls back to BF16 when FP8 operations are unavailable and reports
  unexpected GPU errors, including out-of-memory failures.
- **[MOSS Fast](nodes/image_models/README.md#moss-image-with-ksampler)** is an
  optional CUDA acceleration mode for MOSS-Image INT8 ConvRot checkpoints.
  Enable it in **Load Diffusion Model**. It is off by default and saved with
  the workflow. The same seed can produce slightly different details.
- In one RTX 4060 Ti test, KSampler time dropped from **101.95 s to 42.68 s**
  (2.39× faster) at 1152 × 896, 40 steps, Euler / Simple and CFG 3. This
  measurement excludes initial model loading, prompt encoding and VAE decoding.

## New in 0.1.8

[Release notes](docs/RELEASE_NOTES_0.1.8.md) · [Windows x64 ZIP and SHA-256 checksum](https://github.com/orion4d/SpaghUI/releases/tag/0.1.8)

Start with an example workflow and open **Get models…** on a loader to find
missing weights. This release adds ERNIE-Image generation and Kandinsky
ImageSR restoration, expands depth model selection and improves updates.

Already using SpaghUI? Open **Settings → Updates** to choose a release,
follow `main` or install a downloaded release ZIP. See the
[update and rollback guide](docs/UPDATES.md).

### Image generation, restoration and depth

- **[ERNIE-Image](#ernie-image)** adds Base and Turbo text-to-image workflows
  with Dynamic VRAM and an optional Prompt Enhancer. Thanks to
  [@tritant](https://github.com/tritant) for [#37](https://github.com/orion4d/SpaghUI/pull/37).
- **[Kandinsky ImageSR 2.0 BF16](#kandinsky-imagesr-20-bf16)** restores an image at
  1× or enlarges it at 2× or 4×. The comparison workflow uses separate diffusion
  and VAE loaders. Older ImageSR graphs with inline paths convert when opened.
- **[Depth Anything V2, V3 and Video](#depth-anything)** let you browse for
  weights or paste a path. Each family remembers its last folder. The three
  examples use separate model folders and still recognize the old Small paths.
  The catalogue includes larger variants and metric models for still images.
- **BiRefNet Lite and Full** now share the same inference code. Existing
  checkpoints keep their original formats.

### Finding and using models

- Open **[Get models…](#getting-weights-from-a-node)** from a supported loader,
  even before connecting it. Search its catalogue, confirm a download to a
  local or shared folder, then apply the file to that loader. Opening a
  workflow checks for missing files without starting a download.
- **MaskPro → AI** opens the catalogue for the selected engine. **Ollama**
  can pull a model by tag from the node through your local Ollama server.
  The **TensorRT** folder button opens **Properties** so you can select a
  locally built engine.
- The [upscaler catalogue](#model-manager) includes NMKD Siax, Real-ESRGAN,
  UltraSharp and OmniSR. **Upscale PyTorch (Legacy)** also lists `.pt` and
  `.safetensors` alongside `.pth` files.
- Changing shared model folders refreshes the editor's model lists. Applying
  a LoRA to an empty stack creates its first row. Replacing a LoRA through
  the catalogue clears the previous model's trigger text.

### Editor, updates and reliability

- **MetaPrompt** and **MetaPrompt Ollama** share the same list editor.
  The Ollama version keeps its model controls and presets.
- **Secret Agent** reports processing errors with more context so you can
  identify which operation failed.
- Contributors can [preview and sync source changes](docs/PUBLISHING.md#sync-a-separate-development-installation)
  between a Git checkout and a separate installation. The tool skips local
  workflows, prompt lists, models and the website.
- **Preview Image** keeps the last rendered image when an editor requests
  its inputs. The toolbar now uses the compact SpaghUI logo.
- **[Settings → Updates](#updates-and-version-history)** lets you follow the
  repository, choose a published release or install a downloaded release ZIP.
  You can check versions while you have local edits.
- The [server and browser editor](#source-files) now have separate modules
  for workflows, graph editing, execution and previews. [Automated checks](#automated-checks)
  cover the CPU installation, Python, JavaScript and the editor in Chromium.
  Release ZIPs are prepared on demand.

## New in 0.1.7

[Release notes](docs/RELEASE_NOTES_0.1.7.md) · [Windows x64 ZIP and SHA-256 checksum](https://github.com/orion4d/SpaghUI/releases/tag/0.1.7)

For Git updates, follow the [Windows](#install-on-windows) or [Linux](#install-on-linux)
installation guide. To keep a copy of this version, download **SpaghUI-0.1.7-Windows-x64.zip**.

- **[FIBO 2.0](#fibo-20)** adds native Dev and Edit Turbo nodes for image
  generation and editing. Four workflows cover text prompts, structured VGL
  prompts and reference images. Contributed by [@tritant](https://github.com/tritant)
  in [#36](https://github.com/orion4d/SpaghUI/pull/36).
- **MiniMax H3** now releases the input tensor after the first diffusion
  transformer block. PyTorch can reuse that GPU memory for the remaining
  blocks without changing the VRAM budget or existing workflows. Thanks to
  [@tritant](https://github.com/tritant) for [#35](https://github.com/orion4d/SpaghUI/pull/35).
- **[MaskPro](#maskpro)** now includes **SAM 3.1 Image** and **SAM 3.1 Interactive**
  alongside BiRefNet. Select objects by text or mark them directly on the image.
  Move points, resize or drag rectangles, and preview the mask before applying it.
- **[SAM 3.1 and SegFormer](#segmentation)** add text and interactive image
  selection, video tracking and facial masks. Four example workflows are
  included. Thanks to [@tritant](https://github.com/tritant) for
  [#31](https://github.com/orion4d/SpaghUI/pull/31).
- **[RIFE Interpolation](#rife-interpolation)** increases video frame rates
  while preserving playback speed. Thanks to [@tritant](https://github.com/tritant)
  for [#33](https://github.com/orion4d/SpaghUI/pull/33).
- **[Linux installation](#install-on-linux)** now has Bash scripts for setup
  and launch, contributed by [@tritant](https://github.com/tritant) in
  [#34](https://github.com/orion4d/SpaghUI/pull/34).
- **Dynamic VRAM** releases temporary layer weights after use when keeping
  them would crowd out the next layer or its working memory. MiniMax H3 can
  also release idle transfer buffers under pressure. Thanks to
  [@tritant](https://github.com/tritant) for reporting
  [#32](https://github.com/orion4d/SpaghUI/issues/32).
- **[SDXL and ControlNet Union](#sdxl-and-controlnet-union)** add text-to-image,
  image-to-image and guided generation with KSampler. Seven examples show how
  to connect the nodes. Contributed by [@tritant](https://github.com/tritant)
  in [#28](https://github.com/orion4d/SpaghUI/pull/28).
- **[Depth Anything](#depth-anything)** turns images and videos into depth maps
  and masks. Three examples cover V2, DA3 and Video Depth Anything.
  Contributed by [@tritant](https://github.com/tritant)
  in [#30](https://github.com/orion4d/SpaghUI/pull/30).
- **Workflow cache fix** prevents independent Boolean Switch branches from
  reusing each other's results during a full run. Thanks to
  [@tritant](https://github.com/tritant) for the reproduction in
  [#29](https://github.com/orion4d/SpaghUI/issues/29).
- **[PyTorch upscaling](#using-pytorch-upscale-models)** now has a shared model
  loader. Choose a model folder once, then use the same model for native-scale
  restoration, tiled resizing or [Pixel Shift](#pixel-shift-upscale).
  Three example workflows include an interactive before/after comparison.
- **[Krea 2 Turbo](#krea-2-turbo)** has faster inference for INT8 and INT4
  ConvRot models. Thanks to [@tritant](https://github.com/tritant).
- **[MCP Live](docs/MCP.md#mcp-live)** expands the local server from 8 to 28 tools.
  An assistant can now inspect and edit open workflows, run the active tab and
  undo its last edit. The original tools are still available.
  Thanks to [@tritant](https://github.com/tritant).
- **[Ollama Generate](nodes/ollama_models/README.md)** adds **Thinking** with
  **Auto**, **Off** and **On**. Auto disables thinking for Qwen3-VL to leave
  room for the final answer. Other models keep their server defaults.
  An empty answer now produces an error in the job queue.

## New in 0.1.6

**Thank you to [@tritant](https://github.com/tritant)** for the native Model Manager
([#24](https://github.com/orion4d/SpaghUI/pull/24)) and the media import improvements
([#25](https://github.com/orion4d/SpaghUI/pull/25)).

### Model Manager

Open **Models** next to **Manager** in the toolbar. The built-in catalogue groups
individual model files and bundles of matching components by family.
Browse it offline, then choose which files to download from Hugging Face.
Model weights are separate from the [Windows release ZIP](https://github.com/orion4d/SpaghUI/releases).

### Getting weights from a node

1. Click the **Get models…** arrow in a loader's title bar. The list includes
   installed and downloadable files for that loader. Search by model name or
   format. For a general diffusion, text encoder, VAE or LoRA loader, check
   that the family and edition match the rest of the workflow.
2. Choose a local or shared destination. Check the file size and licence,
   then confirm **Download**. Opening a workflow never starts a download.
3. If the workflow already names the installed file, run it directly.
   Otherwise choose **Apply to workflow**, confirm the selection, and save.
   This changes the selected loader only. When a socket supplies the value,
   edit its upstream node instead. Applying a LoRA to an empty stack creates
   the first row. Changing the model in a row clears its old trigger text.

This also works for SDXL, ControlNet, SAM 3.1, BiRefNet, face parsing, RIFE,
Depth Anything, video and image upscalers. The image upscaler catalogue includes
NMKD Siax, Real-ESRGAN, UltraSharp and OmniSR. The combined Qwen loader requires
its original file layout. In **MaskPro → AI**, use **Get models…** and return
to the editor after installation.

**Ollama** has a separate **Get model…** button. Enter a model tag and confirm
the download through your local Ollama server. For remote servers use **Ollama
Pull Model**. **TensorRT** requires a local engine built for your hardware.
Use the folder button to open **Properties** and choose its directory. For files outside the catalogue,
use the loader's manual controls or **Direct URL** for Safetensors.

### Model Manager tabs

- **Catalogue** lets you search by family or component and choose a local or
  shared destination. **Installed** lists files and lets you remove one at a time
  after confirmation. Check the path before removing a file from a shared library.
- **Downloads** shows progress and lets you pause, resume or cancel transfers.
  Interrupted downloads return paused after a restart.
- **Current workflow** identifies missing files when you open a workflow.
  If a compatible variant is available, use **Apply to workflow** to update the
  loader. Save the workflow to keep the change. To skip the automatic check on
  drag and drop, enable **Settings → Skip model checks when dropping a workflow**.
- **Direct URL** accepts direct HTTPS links to Safetensors files. For gated
  repositories, accept the publisher's terms on Hugging Face and enter a read
  token here. Tokens entered in the dialog last for the current server session.

See the [catalogue guide](spaghui_app/model_catalog/README.md) for supported
families, file checks and download recovery.

### Media imports

The native file picker remembers the last successful import folder separately
for images, audio and video, even after a restart. If a folder is gone, the
picker opens its default location. Audio and video nodes now offer **Browse**
alongside **Upload from browser**. Browser uploads do not change the folders
remembered by the native picker.

### MaskPro

Use **Image → Background removal → MaskPro** or open the **Remove Background / MaskPro**
example. Connect **Load Image** and optionally a grayscale mask, then select **Edit Mask**.
You can also right-click the image in **Load Image** and choose **Open in MaskPro**.
This opens a connected MaskPro or creates one using the original image and its alpha
channel. Existing connections stay intact. If several MaskPro nodes share the image,
choose the one you want from the menu.

The editor supports brushes, lasso and magic wand selections, Bézier paths, Shape Builder,
pixel layers, mask transforms and undo. Manual editing works without model weights.

For automatic cutout, select a visible pixel layer and open **Global Tools & AI → AI**.
Choose **BiRefNet** for background removal or one of the two [SAM 3.1 modes](#segmentation).
Both use the same **SAM 3.1 Multiplex** weights. Install them from **Models → Segmentation**
and refresh the list, or click **Browse…** to select an existing Multiplex
`.safetensors` file. MaskPro remembers its location locally without copying the file.

- **SAM 3.1 Image** accepts a short English prompt such as `sun` or `person, -hat`.
  Adjust **Confidence** and choose **Object** 0 for all matches or a number after sorting.
- **SAM 3.1 Interactive** starts in **Include** mode. Click an object to add a positive
  point. Shift-drag to draw a new rectangle, even inside another one.
  Drag a point or a box to move it. Moving a box leaves the points in place.
  Drag corner or side handles to resize it.
  Right-click a point or the outline of a box to delete just that guide.
  Inside a box, a right-click adds a negative point in **Include** or **Exclude**
  mode and deletes the box in **Rectangle** mode.
  **Esc** during a drag cancels the gesture. **Undo last** reverses one whole edit.
  **Auto preview** is on by default. The mask updates after a brief pause during
  a drag, when you finish an edit or when you undo it. Rapid edits are grouped together.
  Click **Apply** or press **Enter** to commit the preview before saving or exporting.
  **Clear guides** removes the marks and preview. **Esc** returns to the brush
  without committing. Pick a point or rectangle tool to resume.

For both SAM modes, use a negative grow value to shrink the mask. **Apply** replaces
the active pixel mask unless **Keep the current mask** is checked, which combines
the painted areas. A failed search leaves the mask unchanged. Use **Ctrl+Z** to undo
a cutout. The guides are never included in the exported mask.

- **Save & Close** applies visible layers at the original resolution. Painted areas
  become transparent. White on the **Mask** output keeps pixels. **Image** passes
  through the original, and **Image RGBA** uses the mask as alpha. **Invert mask**
  reverses the output.
- Enable **Run after save** on the MaskPro node to queue the active workflow
  when you click **Save & Close**. This option is off by default. MaskPro saves
  the mask and layers first, so if submission fails you can fix the problem
  and click **Save & Close** again without repainting.
- Output wires now stay aligned as the preview loads. ([#23](https://github.com/orion4d/SpaghUI/issues/23))
- **Clear Mask** returns to the connected mask or a fully opaque mask. Without
  an image the canvas uses the mask dimensions, or 512 × 512 if both inputs are empty.
- The workflow references editable revisions in `data/maskpro/projects/`. Back up
  or copy that directory with the workflow to retain layers on another installation.
  Clearing a node leaves previous revisions available for undo and other workflows.
  Place optional PNG brushes in `data/maskpro/brushes/`.

### Workflow editor

- **Right-click a node** to run the workflow up to that node, rename it or
  clone it with or without its incoming links. Right-click a selected node
  to apply actions such as bypass, mute, collapse or disconnect to the whole
  selection. Cluster menus also include **Open cluster** and **Dissolve cluster**.
  Text fields keep the browser's context menu. ([#19](https://github.com/orion4d/SpaghUI/pull/19))
- **Run progress** appears on the right of the status bar. It shows the current
  node, its progress when available, and the total job percentage. For batches,
  it also shows the current image number. The bar disappears when the job ends.
  ([#20](https://github.com/orion4d/SpaghUI/pull/20))
- **Full-screen previews** now fit the entire image on screen, including tall
  portraits and wide panoramas. ([#18](https://github.com/orion4d/SpaghUI/pull/18))
- **Preview Image** keeps its height when you resize the node after switching
  images in a batch. Select the node and use the left and right arrows to move
  between images or grid pages. Double-click an image or thumbnail to open it
  full screen. Use the arrows to browse, then press Esc or double-click to exit.
  ([#11](https://github.com/orion4d/SpaghUI/pull/11))
- **Preview Image** keeps the current zoom level and shows the latest render
  when you zoom in after another run. ([#10](https://github.com/orion4d/SpaghUI/pull/10))
- **Show Text and Display Any** show individual values while the rest of the
  workflow runs. Sequences appear at the end. Resize the node to change the
  text area and save the workflow to keep its size. ([#9](https://github.com/orion4d/SpaghUI/pull/9))
- **Larger nodes** can reach 4,000 px in width and height. Image previews
  can reach 3,000 px in height. ([#7](https://github.com/orion4d/SpaghUI/pull/7))

### Custom Nodes Manager

- **Pack compatibility** uses the numeric part of the SpaghUI version,
  including for development builds. The pack list scrolls independently so the header and footer stay in view.
  ([#17](https://github.com/orion4d/SpaghUI/pull/17))
- **Release lists** come from the community registry's `releases.json` when
  available. This reduces GitHub API calls while browsing. The Manager can
  look up missing entries on GitHub and still verifies the selected release
  and commit before installation. ([#21](https://github.com/orion4d/SpaghUI/pull/21))

### Shared model directories

Open **Settings > Model directories** and select a **Shared models root** such
as `ComfyUI/models`. Click **Save directories** to refresh the model pickers.
SpaghUI searches subfolders, including the legacy `unet` and `clip` folders,
without copying weights. A local file under `models/` wins when two files have
the same relative path. ([#14](https://github.com/orion4d/SpaghUI/pull/14))

You can override the shared root for individual categories such as VAEs, LoRAs,
upscalers and BiRefNet. Settings are saved in `data/model_paths.json` on the
server and survive restarts.

### New image and video workflows

The 14 examples below use local checkpoints and support Dynamic VRAM. Model
weights are separate. Select your files in the loaders before running an
example. **Build Video** requires FFmpeg.

- **[Wan 2.2 TI2V 5B](workflow/Wan%202.2)** generates video from text or a
  starting image using UMT5 XXL, the Wan 2.2 VAE and **KSampler**. Use
  dimensions divisible by 32 and a frame count such as 33, 49 or 81.
  ([#12](https://github.com/orion4d/SpaghUI/pull/12))
- **[RelayVSR](workflow/RelayVSR)** upscales video or image sequences by
  2× or 4×. Match the model and Flash VAE to the same scale. Adjust detail
  from 0 to 100%. For video files you can keep the source frame rate and audio.
  ([#12](https://github.com/orion4d/SpaghUI/pull/12))
- **[LTX-2.5 Distilled](workflow/LTX-2.5)** generates video and audio together.
  Start with **T2VA Direct** for a single pass or **FL2VA** to guide the first
  and last frames. **T2VA** and **I2VA** use a second pass with 2× latent
  upscaling. The transformer and Gemma 4 12B text encoder now accept **BF16**
  or **INT8 ConvRot** checkpoints. The examples use BF16 video and audio VAEs
  and a BF16 spatial upscaler for two-pass workflows. Graph previews now
  identify LTX-2.5 conditioning and show the frame count for AV latents.
  ([#13](https://github.com/orion4d/SpaghUI/pull/13), [#16](https://github.com/orion4d/SpaghUI/pull/16), [preview fix](https://github.com/orion4d/SpaghUI/commit/99246cd57e1da0fcd7d3b22121338eec2f23b65f))
- **[Ideogram 4.6](workflow/Ideogram%204.6)** generates images, edits an image
  or combines multiple references. Each example has a **Magic Prompt** variant
  that expands prompts locally using Qwen3-VL 8B and a dedicated LoRA, with
  GPU acceleration on compatible hardware. Enable **Snapback** to restore
  unchanged areas from the first reference.
  ([#15](https://github.com/orion4d/SpaghUI/pull/15))

### MiniMax H3

- **Inference and video decoding** can overlap weight transfers with GPU
  computation and decode several tiles at once when memory allows. During
  segmented decoding, the VAE can reuse unchanged windows between clips.
  Existing workflows need no changes. ([#22](https://github.com/orion4d/SpaghUI/pull/22))
- **Motion Context** uses the end of a sampled clip to guide the next one.
  Choose 5, 22, 39 or 56 frames and use **Trim frames** to remove the overlap
  when joining clips. ([#8](https://github.com/orion4d/SpaghUI/pull/8))
- **Latent Mask** lets you regenerate selected parts of a sampled video with
  Euler while preserving its audio. White regenerates, black keeps the source
  and gray blends the two.
- **KSampler** supports Euler, Euler ancestral and Heun for unmasked sampling.
  Use denoise 1 with an empty AV latent. For partial denoising, start with a
  sampled AV latent. DDIM Uniform and KL Optimal now start correctly with an
  empty latent. Simple and DDIM Uniform also handle very low denoise values.

### Custom node development

- **Graph API** lets web modules inspect nested workflows with
  `getGraphSnapshot()` and change node modes or bypass groups with
  `editGraph()`. These changes support undo. ([#6](https://github.com/orion4d/SpaghUI/pull/6))
- **Dynamic inputs** can close gaps when a connection is removed. Set
  `compact_dynamic_ports=True` to opt in. H3 Ref2VA keeps paired video and
  audio inputs together when it moves them. ([#5](https://github.com/orion4d/SpaghUI/pull/5))

Thanks to [tritant](https://github.com/tritant) for these contributions.

## New in V 0.1.5

- **Fill / Gradient Generator** now supports up to ten color stops with
  individual transparency. Drag stops along the gradient bar or enter exact
  percentages. Solid mode uses one opaque color. A single-color gradient fades
  to transparency, with a movable end point. Workflows and presets retain
  custom positions, and older presets keep their evenly spaced stops.
- **Local MCP server** lets an assistant browse saved workflows and installed
  nodes, submit and stop jobs through SpaghUI's queue, and retrieve results.
  Open **MCP** after **Export** to enable access or copy the client
  configuration. Access is disabled by default and the setting persists across
  restarts. [MCP setup guide](docs/MCP.md)

## New in V 0.1.4

The **Custom Nodes Manager** lets you browse the community registry, resolve
missing nodes in the current workflow, and install native SpaghUI packs from
stable GitHub releases. Open **Custom Nodes Manager** in SpaghUI to enable,
disable, uninstall, update or select a previous release of a pack. Restart
SpaghUI to apply changes.

Community packs live in `data/custom_nodes/`. The Manager caches the catalog for
offline browsing and retains previous pack folders in
`data/custom_nodes_backups/` after a successful update. If an updated pack fails
to load, SpaghUI restores the previous version. To start without community packs,
run `lancer_windows.bat --safe-mode`.

When a node is unavailable, SpaghUI keeps its connections and the non-sensitive
parameters identified by its last known field schema. If the schema is unknown,
SpaghUI protects the original workflow from overwrite and offers a sanitized
export.

Thanks to tritant for the Manager and the independent community registry.
[Manager contribution](https://github.com/orion4d/SpaghUI/pull/4) ·
[Community Registry](https://github.com/tritant/SpaghUI-Registry)

## New in V 0.1.3

- **Native MiniMax H3 audiovisual generation** ([#3](https://github.com/orion4d/SpaghUI/pull/3)):
  text-to-video with audio (T2VA), first/last-image conditioning (FL2VA),
  and image, video and audio references (Ref2VA). Includes dedicated audiovisual
  encoding/decoding nodes, a reusable **Build Video** node, and three example
  workflows in [workflow/MiniMax H3](workflow/MiniMax%20H3).
  Uses SpaghUI's existing KSampler, DynamicVRAM and LoRA support without a
  ComfyUI server or a Diffusers pipeline. Model checkpoints are obtained
  separately; video building requires FFmpeg, and video-file references also
  require FFprobe on PATH. V 0.1.3 introduced Euler / Simple sampling
  with denoise set to 1. NVFP4 support is implemented but has not been validated
  on Blackwell hardware.
- **Krea 2 ConvRot compatibility** ([#2](https://github.com/orion4d/SpaghUI/pull/2)):
  support for Qwen3-VL 4B INT8 ConvRot text encoders and Krea 2 INT4
  (`convrot_w4a4`) diffusion checkpoints, including mixed quantization.
  INT4 weights remain packed, with integration into the existing LoRA
  and DynamicVRAM mechanisms.
- **Workflow session and panel persistence** ([#1](https://github.com/orion4d/SpaghUI/pull/1)):
  open workflows, tabs, canvas views and panel layout are restored after
  a page refresh or restart. Autosave preserves unsaved work in the browser,
  with a recovery option if restoration fails. Passwords must be entered again;
  export important workflows for a permanent backup.

**Special thanks to [tritant](https://github.com/tritant)** for contributing
the MiniMax H3 integration, Krea 2 ConvRot support, and session persistence
improvements.

## Install on Windows

Use **Git** to follow the main branch and update your installation with
`git pull --ff-only`. Install **[Python 3.13 x64](https://www.python.org/downloads/windows/)**
and **[Git for Windows](https://git-scm.com/install/windows)** first.

Open PowerShell in the folder where you want to install SpaghUI and run the
commands below. Cloning creates a **SpaghUI** subfolder at that location.
The installer can also be started by opening that subfolder in Explorer and
double-clicking **installer_windows.bat**.

~~~powershell
git clone https://github.com/orion4d/SpaghUI.git
cd SpaghUI
.\installer_windows.bat
~~~

The installer creates an isolated **.venv**, installs the pinned dependencies
from **requirements.txt**, and checks the installation. After it succeeds, run:

~~~powershell
.\lancer_windows.bat
~~~

The browser opens at the address printed in the console, normally
http://127.0.0.1:8189. Keep the cloned folder for future updates.

**Windows ZIP.** For a fixed version, download **SpaghUI-0.1.9-Windows-x64.zip**
and **SpaghUI-0.1.9-SHA256SUMS.txt** from the
[0.1.9 release](https://github.com/orion4d/SpaghUI/releases/tag/0.1.9).
Verify the checksum, extract the ZIP into a new writable folder and run
**installer_windows.bat**. When installation finishes, run **lancer_windows.bat**.
Choose the Windows x64 archive for in-app updates. It includes a release manifest.

See [INSTALLATION.md](INSTALLATION.md) for manual commands, CPU/CUDA choices,
optional TensorRT, and external applications. Model weights are separate;
see [docs/MODELS.md](docs/MODELS.md). Python packages require an Internet
connection during installation. Workflows run locally.

The launcher uses **.venv** first, then an existing **venv**. Keep the server
console open while using the app. It can reconnect to an already-running
server from the same project. Startup errors are saved in data/logs/.
If that port belongs to another installation or application, SpaghUI chooses
a free port automatically and remembers it for this installation. Reopening
the same installation reuses its own server. Use --port 8190 to request a
specific port; an occupied explicit port produces a clear error.

The versioned ZIP targets Windows x64. For Linux, use the [Bash scripts](#install-on-linux).
On macOS, set up a virtual environment and a compatible PyTorch build manually.

The repository and ZIP contain no environments, weights, personal lists,
user-installed fonts, saved creations, imports, generated images or cached settings.
The included workflows use neutral example images and prompts.

Licence: [MIT](LICENSE), with [third-party notices](THIRD_PARTY_NOTICES.md).

## Install on Linux

Install Git, Bash and 64-bit Python 3.12 or 3.13 with the `venv` module.
Run these commands from a writable parent directory.

~~~bash
git clone https://github.com/orion4d/SpaghUI.git
cd SpaghUI
bash scripts/installer_linux.sh
bash scripts/lancer_linux.sh
~~~

The installer creates or reuses `.venv`, installs the dependencies from
`requirements.txt` and checks the environment. It keeps an existing PyTorch
backend by default and checks for an NVIDIA GPU on a fresh install.
Use `--mode cpu` or `--mode cuda` to choose explicitly. TensorRT is optional
with `--mode cuda --tensorrt`. Run `bash scripts/installer_linux.sh --help`
for all options.

On a graphical desktop the launcher opens the browser. On a headless server
it prints the local address. To connect from another computer, forward the
port over SSH. For example, if the server prints port 8189, run
`ssh -N -L 8189:127.0.0.1:8189 user@server` on your computer and open
`http://127.0.0.1:8189` there.

## Updates and version history

In **Settings → Updates**, click **Check for updates** to list the repository
branch and GitHub Releases. Choose **Repository** for the latest development
commit or **GitHub Releases** for a specific published version, including a downgrade.
**Choose local ZIP…** opens a downloaded SpaghUI release archive.
If a backup is available, choose **Previous installations** to restore it.
Select **Install selected version**, confirm the replacement and restart
from Settings.

For in-app updates, install from a Git clone or the **Windows x64 ZIP**
attached to a release. GitHub's **Code → Download ZIP** and **Source code**
archives lack a reliable release manifest. If you started from one of those
archives, install in a separate folder and keep the original until you have
copied your workflows and other personal files.

Git clones use the configured origin. You can check for updates with local
edits. Commit or stash changes to tracked files before installing an update.
For offline installation in a clone, the ZIP must match a local release tag.
ZIP installations check the manifest, back up application files and keep
existing workflows. Only use release ZIPs from a trusted source. Wait for jobs to
finish before installing. Restart restores open tabs without passwords.

With the virtual environment activated, manual updates use `git pull --ff-only`,
then `python scripts/update_dependencies.py` if requirements changed. Stop the
server first so Windows can replace loaded dependency files. See
[docs/UPDATES.md](docs/UPDATES.md) for downgrade and return-to-latest commands.
There is a single dependency file: **requirements.txt**, including pinned
transitive versions and optional TensorRT declarations. **VERSION** identifies
the installed build. Git installations also show their current commit.

## Using the workflow editor

- **＋** opens a blank workflow in a new tab. Drop a workflow JSON file on the
  canvas or use **Open**. The **Workflows** panel lists saved JSON files in
  the project. **×** closes a tab and prompts before discarding unsaved changes.
- **MCP Live** lets a connected assistant inspect unsaved edits, switch tabs,
  edit nodes and run the visible graph. **Enable MCP access** also enables
  these actions. Use **Save** to keep changes to the workflow file.
  [MCP setup guide](docs/MCP.md)
- Drag a node from the **Nodes** panel, or use **＋ Add**, right-click, or
  double-click the canvas to search. The left panel and **Properties** collapse
  independently. Use **Settings** to control the grid, optional **Snap to grid**,
  gauges, and console scrolling. Snapping follows the grid when moving nodes,
  selections or groups, and preserves their internal spacing.
- Drop a file onto **Load Image** or click the preview to browse. Right-click
  the preview to copy the image or open it in another tab. The node also
  outputs the filename, directory, metadata, grayscale alpha mask, width and height.
  The native picker supplies the original directory. Browser uploads supply
  the local import directory.
- Drag an output port to an input port to connect them. Pull a cable from its
  input onto the canvas to disconnect it, or onto another input to move it.
  Right-clicking an input also disconnects it.
- Drag a node's title to move it. Hold **Alt** while dragging to duplicate the
  selection with its internal connections. Use the chevron to collapse a node,
  drag its lower-right corner to resize it, and scroll to zoom. You can also
  type a percentage from 20% to 225% in the canvas toolbar. With two or more
  nodes selected, the alignment controls line up their edges or centers.
- **Console** shows the same SpaghUI execution events as the launcher terminal,
  including queued jobs, node timings, cached results, and errors.
- **▶** runs connected workflow outputs. **Ⅱ** and **■** take effect after
  the current node. **▶** also resumes a paused run. CPU and RAM usage comes
  from the system. GPU and VRAM gauges use `nvidia-smi` when available.
- **Preview Image** displays the result on the canvas. Scroll over a single
  image or use **＋ / −** to zoom. Turn on **Hand tool** and drag to pan,
  or hold **Shift** while dragging. Use **Fit** to reset the view. Zoom loads the cached original, including the selected
  image in a batch. **Save Image** writes PNG, JPEG, WebP, or TIFF to
  `data/outputs/`. Set **Subfolder** (for example `portraits/selected`) to organize
  saved files. **Export PNG** in **Properties** downloads the image.
- **Image Comparer** displays inputs A and B on the same node. Drag the divider
  or switch to **Toggle** to alternate between images. **Swap A and B** reverses
  their order. Enable **Match size** to align an original and its upscale in
  the same frame while preserving their proportions. Scroll over the
  comparison or use **＋ / −** to zoom both
  full-resolution images together. Turn on **Hand tool** and drag to pan both
  images together. Turn it off to drag the divider again. **Fit** resets the view.
- **Generate 3D LUT** estimates a LUT from a pair of images and exports CUBE,
  3DL, or CSP. **Apply 3D LUT** accepts a linked LUT or an imported CUBE file.
- **ColorGrading** includes chainable **Color Pro** effects and the **Curves Pro**
  editor. Select an effect to import or export its JSON settings from
  **Properties**.
- **Routing** includes **Boolean Switch**, **Execution Gate**, and **Dynamic
  Splitter**. **FileIO** includes **Super Saver** for images, captions, and text
  exports to `data/outputs/`.
- **Format Text (f-string style)** fills `{0}` through `{4}` with linked values.
  **Text Wrapper** surrounds a text with a preset pair or custom delimiters.
- **Composition** includes grid and circular clones from one image or a folder.
  Each clone node outputs the image and an alpha mask of the clones.
- **Mosaic: Tile & Export** outputs an image sequence and an output folder.
  Use **Run** to write tiles to `data/outputs/tiles/`. Connect the sequence to
  **Mosaic: Assemble (Batch)**, with image processing in between as needed.
  **Mosaic: Assemble (Folder)** accepts the folder directly or opens an existing
  one. Choose **Filename regex** to position tiles named like `tiles_r00_c01.png`.
- **Save** asks for a name, writes a JSON file into the project's `workflow/`
  directory, and renames the tab. The file contains the graph, settings, and
  image references. To move a project, copy `data/assets/` as well and check
  the model folders on the destination machine.

## Community chat

Click **Chat** next to **MCP**, choose a nickname and click **Join #spaghui**.
For a registered Libera.Chat account, expand **Registered nickname** and
enter the matching password for SASL authentication. If the nickname is in
use in another IRC client, disconnect there first or choose a different nickname.

- **Public room.** Others may see your IP address and log messages. Never
  post passwords, tokens or private data. Only plain text goes to the room.
  Workflows and media are never attached. Private messages and IRC commands
  are disabled. Each message can contain up to 400 UTF-8 bytes.
- **Opt in.** Only joining opens an outbound TLS connection from the local
  Python server to irc.libera.chat on port 6697. No extra service is required.
  One browser tab can use chat at a time per SpaghUI server.
- **While connected**, click the online count for the member list. Hiding
  chat keeps it connected and counts unread messages. Use **Disconnect** to
  leave. Closing the tab requests disconnection. If the tab stops responding,
  the server expires the connection after about three minutes.
- **Storage.** The browser remembers the last nickname. SpaghUI keeps up to
  200 messages and the optional password in memory for the session, including
  up to three reconnection attempts after a network interruption.

## Local generative models and Ollama

- [Local image models](nodes/image_models/README.md): FLUX.2 Klein 4B/9B,
  Qwen Image 2.1, Z-Image, and MOSS-Image. Klein and Qwen support reference-image
  editing. They all use separate loaders, text/VAE nodes and KSampler,
  including img2img, with the loader memory controls. No ComfyUI server is required.
- [ERNIE-Image](#ernie-image) generates images from text with Base or Turbo.
  Both examples use separate diffusion, text encoder and VAE loaders.
- [FIBO 2.0](#fibo-20) generates or edits images with Dev or Edit Turbo.
  Both nodes handle sampling internally and output an image directly.
- [Ollama](nodes/ollama_models/README.md): installed/running models, model
  details, load/unload, pull, copy, delete, and text or vision generation.

- [Ultimate SD Upscale](nodes/ultimate_sd_upscale/README.md): optional neural
  pre-upscale, tiled img2img and seam repair using native diffusion components.

These packs contain their own Python and web code. Move a pack folder outside
`nodes/` and restart SpaghUI to disable it.

## Local image processing

The catalog covers filters, channels, PBR textures, adjustments, composition,
dimensions, analysis, generation, and transformations for still images. Nodes
run locally with Pillow, NumPy, OpenCV, or SciPy. Workflows pass images with
8 bits per channel.

**Convert Color Model** preserves the components in the workflow. **Automatic**
detects the upstream model. Previews and PNG exports use RGB with optional
alpha. Use TIFF to retain all four CMYK channels losslessly, or JPEG to compress
them. Imported CMYK images retain their embedded ICC profile. RGB to CMYK uses a
generic separation.

To test multiple outputs, connect **Load Image → Separate RGBA Channels** and
wire each channel into **Combine RGBA Channels**. Workflows saved before named
outputs still load.

## Utilities

- Connect **Number Range → Math → Accumulate** to apply an operation to each
  value, then calculate the sum, product, minimum, or maximum. A range can hold
  up to 10,000 values. Text previews show up to 100 values. **Save Image** writes
  one image per item when connected to a sequence.
- **Condition** and **Switch** evaluate the selected branch. **Pass Through**
  forwards a value. **Execution Number** increases on **Run**, while previews
  use the current execution number.
- **Random Number** outputs both the generated number and the seed used.
  An unconnected seed on **Fixed** stays constant. On **Run**, **Random** picks
  a different seed, and **Increment** or **Decrement** steps by one. The seed wraps
  within 0–1,000,000. A linked seed overrides the mode and is clamped to that
  range. Previewing an output uses the current seed.
- **Text** and **Note** use full-width multiline editors. Resize the node for
  more room. Turn on **Markdown preview** to see formatted notes while typing.
- In **Text Pattern**, `{1}` inserts the first input. In regex nodes, `{0}`
  means the entire match, `{1}` means the first group, and `{name}` refers to
  a named group. Double braces appear literally.
- **Directory** accepts a path typed or selected with **Browse…**.
  **Copy to Clipboard** copies during a workflow run. On Linux it uses
  `wl-copy` or `xclip`.

## Secret Agent

Secret Agent includes nodes for encoding, encryption, Morse and phonetics,
visual codes, watermarking, audio, video, documents, files, visual archives,
and text. Each node has a folder under `nodes/`. Adapted code is distributed
under its [MIT license](nodes/SECRET_AGENT_LICENSE.txt).

- Connect **Create Standard QR Code → Read Visual Code** to verify a code.
  Use the reader's preview buttons to select an output.
- **Load Audio** accepts WAV, FLAC, MP3, Ogg, AAC, AIFF and ALAC (including M4A
  containers). Its player works as soon as the file is imported. **Listen
  Audio** plays the audio produced by a workflow. AAC and ALAC decoding use
  FFmpeg on PATH. **Save Audio** writes WAV, FLAC, or MP3. Imported files are
  stored in `data/files/`, and playback WAV files are cached in `cache/audio/`.
  The graph accepts up to 64 million decoded samples across all channels
  (about 11 min 06 s for 48 kHz stereo).
- Connect **Load Audio → Audio to Base64 → Save Text File** to export a
  Base64-encoded PCM16 WAV. The sample rate and channels are preserved.
  A compressed source such as MP3 produces a much larger text file.
- Running a workflow publishes its exports to `data/outputs/`. For example, link
  the path from **Export QR Sequence** to **Read QR Sequence**. To read a video
  exported by a previous run, import the file.
- **Embed Workflow JSON in PNG** writes a SpaghUI workflow to PNG metadata.
  Drop the image onto the canvas to open the workflow. The reference
  project's examples use a different workflow format.
- Password fields are kept in memory. Enter passwords again after reopening a
  saved workflow.
- Video muxing requires `ffmpeg` and `ffprobe` on PATH. OCR uses Tesseract
  and its installed language packs.

## ERNIE-Image

Open **Workflows → ERNIE-Image** and choose a text-to-image example. Both
require a CUDA GPU with BF16 support. Use **Models → Current workflow** to
check the diffusion model, Ministral 3B text encoder and FLUX.2 VAE.
The workflows use Dynamic VRAM and generate a 1024 × 1024 image by default.

| Workflow | Diffusion weights | Starting settings |
| --- | --- | --- |
| [Base](workflow/ERNIE-Image/ERNIE-Image%20-%20Base%20-%20Text%20to%20Image.json) | INT8 ConvRot in the example, or BF16 | 20 steps, CFG 4, optional negative prompt |
| [Turbo](workflow/ERNIE-Image/ERNIE-Image%20-%20Turbo%20-%20Text%20to%20Image.json) | BF16 | 8 steps, fixed CFG 1 |

Match the diffusion weights to the generator. Both generators accept the
BF16 or INT8 ConvRot version of Ministral 3B and return an image directly.
To change the aspect ratio, set **Width** and **Height** in multiples of 16.

To expand a short description, add **ERNIE-Image Prompt Enhancer**. Use a
second **Load Text Encoder** for `ernie-image-prompt-enhancer.safetensors`.
Connect it to the enhancer, enter your description and connect its **Prompt**
output to the generator's **Prompt** input. The supplied examples work without
this optional model.

## Kandinsky ImageSR 2.0 BF16

Open [Kandinsky ImageSR 2.0 – Before and After](workflow/Upscale/Kandinsky%20ImageSR%202.0%20-%20Before%20and%20After.json)
under **Workflows → Upscale**. In **Models → Catalogue → Upscale**, choose
**Kandinsky ImageSR 2.0** and install the **4B BF16** bundle (8.1 GB).
You can also use **Models → Current workflow** to check both files.
The node runs locally on a CUDA GPU with native BF16 support. It uses
the existing SpaghUI dependencies and needs no ComfyUI installation.

| Component | Default path under the local or shared models folder |
| --- | --- |
| Transformer | `diffusion_models/kandinsky_imagesr_2_0_bf16.safetensors` |
| VAE | `vae/kandinsky_imagesr_2_0_vae.safetensors` |

Use **Load Diffusion Model** for the transformer and **Load VAE** for the VAE.
Connect both to **Kandinsky ImageSR 2.0 BF16** along with **Load Image**.
The example uses full GPU for inference. **Image Comparer** shows both images.
The editor converts earlier workflows with inline model paths on opening.
Use **1×** for restoration at the original size, **2×** or **4×** to enlarge.
Start at **Creativity 4**. Lower it toward 0 for closer fidelity or raise it
toward 8 for more invented detail. The model processes 1024 px output tiles
with 25% overlap. Alpha is resized separately. Output is limited to 40.96 MP.
The example leaves **Save Image** bypassed until you enable it.

[Official weights](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) ·
[ImageSR source](https://github.com/kandinskylab/kandinsky-image-sr)

## Using PyTorch upscale models

Open **Workflows → Upscale** and choose one of the three PyTorch examples
below. Each uses **Load Upscale Model** and compares the original image with
the result. [Kandinsky ImageSR](#kandinsky-imagesr-20-bf16) uses separate
diffusion and VAE loaders.

| What you want to do | Example workflow | Processing node |
| --- | --- | --- |
| Restore at 1× or enlarge at the model's native scale | [PyTorch - Native scale](workflow/Upscale/PyTorch%20-%20Native%20scale.json) | Upscale Image (using Model) |
| Choose the final size independently of the model, from 1× to 16× | [PyTorch - Tiled 5x](workflow/Upscale/PyTorch%20-%20Tiled%205x.json) | Tiled Image Upscale (With Model) |
| Blend several aligned passes at the model's native scale | [PyTorch - Pixel Shift - Before and After](workflow/Upscale/PyTorch%20-%20Pixel%20Shift%20-%20Before%20and%20After.json) | Pixel Shift Upscale |

### Run your first comparison

1. In **Load Upscale Model**, click **Browse…** or enter the folder path and
   click **Apply**. SpaghUI remembers this folder locally for all instances of
   the loader. **Default** returns to the configured `upscale_models` location.
2. Select a model. The examples reference `4x_NMKD-Siax_200k.pth`. Weights
   are separate from SpaghUI. You can substitute any RGB image-to-image model
   that Spandrel recognizes. Click **Refresh list** after adding a `.pth`,
   `.pt` or `.safetensors` file directly inside the selected folder.
3. Keep the sample in **Load Image** or drop in your own image. Click **Run**.
4. Drag the divider in **Image Comparer**. **A** shows the original on the
   left and **B** shows the result on the right. **Match size** is enabled so
   you can zoom into the same detail on both sides.
5. **Save Image** starts in bypass mode. To write a PNG, disable bypass on
   that node and run the workflow again.

To build your own graph, connect **Load Upscale Model** and **Load Image** to
the two inputs of a processing node. For comparison, connect the original to
**Image A** and the processed image to **Image B**.

### Tiled upscaling and GPU memory

A 4× model turns a 1,280 × 1,280 image into 5,120 × 5,120 pixels. In the
**Tiled 5x** example, SpaghUI runs the same model once per tile and resamples
the result to 6,400 × 6,400 pixels. That reaches the **40.96 MP** output limit.
The extra enlargement comes from interpolation.

| Setting | Starting point | What it controls |
| --- | --- | --- |
| Tile size | 512 px | Lower it to 256 px to reduce GPU memory use. |
| Overlap | 32 px | Shared input pixels between tiles. Try 64 px if seams are visible. The maximum is half the tile size. |
| Feather | 0 | Blends across the full overlap. A positive value sets the blend width in output pixels. |
| Precision | Auto | Uses FP16 on compatible CUDA models and FP32 otherwise. |
| Release model | Off | Turn it on to free the cached upscaler after processing. |

**Tiled Image Upscale** and **Pixel Shift Upscale** report the last input and
output sizes, scale, tile count and precision. If GPU memory runs out during
tiled inference, SpaghUI retries with smaller tiles down to 64 px. Models
that require the full image run in a single pass per transformation.

Existing **Upscale PyTorch (Legacy)** workflows keep their original folder,
`.pth` loader and 24 MP limit.

### Pixel Shift Upscale

Pixel Shift uses a single input image. The first pass runs without a shift
or flip. Later passes use small translations and flips. SpaghUI reverses
each transformation at the output scale and blends the aligned predictions.
All tiles use the same sequence of transformations.

Start with **4 passes**, **Seed 42**, **Shift 0.5 px**, **Bicubic** and
**Mix**. Compare fine textures and edges at the same zoom. Try **8 passes**
with the same seed to judge whether the extra processing time is worthwhile.

- **Mean** averages predictions as they arrive and uses the least memory.
- **Median** reduces the effect of outliers across passes.
- **Mix** combines both. **Median weight** ranges from 0 (mean) to 1 (median)
  and defaults to 0.5.
- **Sharpen** applies an unsharp mask after fusion. For a single-pass baseline,
  set **Passes** to 1 and turn off **Sharpen**.

Connect a **Seed** node in randomize mode to vary the shifts on each run.
The output is an **8-bit SDR image** at the model's native scale. SpaghUI
resizes the alpha channel separately.

## Trying TensorRT on an RTX GPU

In **Upscale TensorRT** properties, click **Browse…** or enter an absolute path
under **Model directory**, then click **Apply**. The TensorRT directory is shared
by TensorRT nodes, is independent of the PyTorch directory, and persists across
restarts. The list includes `.engine`, `.plan`, and `.trt` files in that
directory. Click **Refresh list** after adding files. **Default** restores the
project's `models/` directory.

Use an environment with CUDA-enabled PyTorch, NumPy, and TensorRT. Install a
compatible build using the [PyTorch selector](https://pytorch.org/get-started/locally/)
and the [NVIDIA pip guide](https://docs.nvidia.com/deeplearning/tensorrt/latest/installing-tensorrt/install-pip.html).
These examples use `.venv`.

Check CUDA from the same Python interpreter used by the server:

```powershell
.\.venv\Scripts\python.exe -c "import torch, tensorrt; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), tensorrt.__version__)"
```

Install ONNX to generate the demo model, then build the local engine:

```powershell
.\.venv\Scripts\python.exe -m pip install onnx numpy
.\.venv\Scripts\python.exe -m spaghui_app.build_engine models\demo.onnx models\demo.engine --demo
```

The demo performs 2× nearest-neighbor upscaling. Connect **Load Image →
Dimensions → Upscale TensorRT → Preview Image**, set **Dimensions** to 256 × 256,
select `demo.engine`, and run. The expected output is 512 × 512 pixels.
If the ONNX file already exists, run the command without `--demo`. Select the
default model directory if you configured another one.

To use your own model, place a trusted `.engine`, `.plan`, or `.trt` file in the
configured directory, or build an engine from ONNX:

```powershell
.\.venv\Scripts\python.exe -m spaghui_app.build_engine models\my_model.onnx models\my_model.engine
```

For a dynamic model with square inputs, add `--sizes 128 256 512` to set the
minimum, optimal, and maximum sizes. Select the engine and size the
**Dimensions** node accordingly. The node expects one NCHW RGB input and one
output, batch size 1, FP16 or FP32, RGB values normalized to [0, 1], linear
TensorRT format, and output dimensions known before inference. Alpha is resized
separately. Models with different preprocessing, diffusion pipelines, and
TensorRT for RTX require dedicated integration.

TensorRT timings include preprocessing and transfers. The first run also
includes engine loading. Pillow uses 8-bit RGBA images on the CPU.
Preview images are limited to 1,000 pixels on the longest side. Exports use the
processed resolution.

## Segmentation

Open an example, load your own image or video, then check **Models → Current
workflow** for the required weights. The three SAM nodes share the SAM 3.1
Multiplex checkpoint. SegFormer uses a separate face parsing model.

- [SAM 3.1 Image](workflow/Segmentation/SAM%203.1%20Image.json) selects objects
  from short English descriptions. Try `person, -hat` to exclude a hat.
  Set **Object** to 0 for all matches or choose one by confidence, size or
  position. Outputs include a mask, cutout, preview and bounding box.
- [SAM 3.1 Interactive](workflow/Segmentation/SAM%203.1%20Interactive.json)
  lets you draw rectangles and add inclusion or exclusion points on the image.
  Click **Edit selection** on the standalone node. Choose **Apply** to update
  the node without running the workflow, or **Apply & run** to queue it too.
  If submission fails, the node keeps your points and rectangles. Click
  **Apply & run** again to retry.
- [SAM 3.1 Video](workflow/Segmentation/SAM%203.1%20Video.json) tracks subjects
  from a prompt or a first-frame mask. A connected mask takes priority.
  The example sends preview frames and FPS to **Build Video**. Connect
  **Mask frames** or **Cutout frames** instead to use those results.
- [SegFormer Face Parsing with SAM 3.1](workflow/Segmentation/SegFormer%20Face%20Parsing%20-%20SAM%203.1.json)
  uses a SAM mask to focus **Face region** on a portrait. This experimental
  node offers 19 classes and three presets, **Retouch**, **Face** and **Head**.
  The mask and cutout retain the original dimensions.

## RIFE Interpolation

Open [RIFE Interpolation](workflow/RIFE/RIFE%20Interpolation.json) and select
one of the five models in **Models → Video → RIFE**. Versions 4.25 and 4.26
come in standard and Heavy variants. Version 4.25 also has a Lite variant.

Browse for a constant-frame-rate video or connect a sequence and set
**Sequence FPS**. Choose **Multiply FPS** with a factor of 2 to turn 24 FPS
into 48 FPS, or choose **Target FPS** for a specific rate such as 60 FPS.
Output is limited to 120 FPS and 10,000 frames. **Scene cut** avoids blending
unrelated shots. Set it to 0 to disable detection.

RIFE runs on CPU or CUDA. **GPU batch → Auto** adapts to available VRAM.
Enable **Keep audio** to use the original track or a connected replacement.
The example sends **Frames**, **Audio** and **FPS** to **Build Video**
for preview and export.

## FIBO 2.0

Open **Diffusion → FIBO 2.0** or start with one of the four example workflows.

| Node | Text to image | Edit with references | Sampling |
| --- | --- | --- | --- |
| FIBO 2.0 Dev | [Dev generation](workflow/FIBO2/FIBO%202.0%20-%20Dev%20-%20Text%20to%20Image.json) | [Dev edit](workflow/FIBO2/FIBO%202.0%20-%20Dev%20-%20Edit.json) | 50 steps and CFG 5 by default, both adjustable |
| FIBO 2.0 Edit Turbo | [Turbo generation](workflow/FIBO2/FIBO%202.0%20-%20Turbo%20-%20Text%20to%20Image.json) (experimental) | [Turbo edit](workflow/FIBO2/FIBO%202.0%20-%20Edit%20Turbo.json) | Fixed at 4 steps and CFG 1 |

**Requirements.** Both variants require a CUDA GPU with BF16 support, including
when using INT8 ConvRot. The examples use INT8 ConvRot and Dynamic VRAM.
In **Models → Catalogue**, search for **FIBO 2.0** and choose the matching
Dev or Edit Turbo bundle. Each bundle includes the diffusion model, the
Qwen3-VL 4B encoder also used by Krea 2, and the FLUX.2 VAE. To use BF16,
select the corresponding weights in the loaders of the same workflow.

- **Generate** from a plain prompt or structured VGL JSON. With no reference
  connected, **Width** and **Height** set the output size in multiples of 16.
- **Edit** by connecting up to 16 reference images. Refer to them in the
  instruction with `<image_1>`, `<image_2>` and so on. For JSON edits, include
  an `edit_instruction` field. **Auto** follows the first reference's aspect
  ratio at about one megapixel. Select **Manual** to set the dimensions.
- **Mask an edit** by connecting exactly one reference and a mask of the same
  dimensions to **Edit mask (white)**. White regions are filled with gray
  before generation. The model can also change pixels outside those regions.

## SDXL and ControlNet Union

Open [Text to Image](workflow/SDXL/SDXL%20-%20Text%20to%20Image.json) or
[Image to Image](workflow/SDXL/SDXL%20-%20Image%20to%20Image.json) in SpaghUI.
Use **Models → Current workflow** to check for missing weights. The examples
use `sd_xl_base_1.0.safetensors` in `models/diffusion_models/`.

1. Select a complete SDXL Base checkpoint in **Load Checkpoint (All-in-One)**.
   Connect **Model** to **KSampler** and **CLIP** to both **SDXL Text Encode**
   nodes for the positive and negative prompts.
2. Start with **SDXL Empty Latent** for a new image. To edit an existing image,
   use **SDXL VAE Encode** with the loader's **VAE** and lower **Denoise**
   below 1. The image-to-image example uses 0.55.
3. Choose Euler, Euler Ancestral or Heun in **KSampler**. Connect its latent
   output and the loader's **VAE** to **SDXL VAE Decode**. Compatible LoRAs
   can adjust the linear projections of the SDXL UNet.

For guided generation, open a [ControlNet Union example](workflow/SDXL/ControlNet%20Union).
The five workflows cover Canny, Lineart, Depth Anything V2, OpenPose and
ADE20K segmentation. Select Xinsir Union or Union ProMax in **Load ControlNet**.
Insert **Apply ControlNet** between the checkpoint loader and KSampler, then
connect the ControlNet and the preprocessor output. **Auto** reads the guide
type from the preprocessor. Choose the mode manually for an external map.

Adjust **Strength**, **Start** and **End** to control how strongly the guide
applies and during which fraction of sampling. Chain guides from the same
Union file to combine them. **SDXL · ControlNet Upscale** adapts the guides
to each tile and seam during tiled upscaling.

## Depth Anything

Open a Depth Anything example. If its weights are missing, **Models → Current
workflow** opens automatically. Choose **Download** next to the requested file
and confirm the destination. SpaghUI creates the folder, checks the SHA-256
digest and installs the file. Once the download finishes, run the workflow.
Opening an example never starts a download on its own.

To use another size, expand **Other models** and choose **Apply to workflow**
after installation. You can also choose **Get models…** in the node's weights
list to browse the catalogue for that family. The default installation paths
are relative to the local or shared `models/diffusion_models/` directory.

| Node | Folder | Downloadable variants |
| --- | --- | --- |
| Depth Anything V2 | `depth_anything/v2/` | Small, Base, Large, Metric Large (Hypersim or Virtual KITTI) |
| Depth Anything 3 | `depth_anything/v3/` | Small, Base, Large, Giant, Mono Large and Metric Large |
| Video Depth Anything | `depth_anything/video/` | Small, Base and Large (temporal weights) |

**Browse…** still accepts local SafeTensors files and trusted PyTorch state
dictionaries (`.pth` or `.pt`), including native V2 Giant weights. You can
also paste a path. SpaghUI remembers the last folder opened with **Browse…**
separately for each family. The workflow stores the selected file. If you
share a workflow with an absolute path, the recipient may need to select the
file again. The original Small examples and their older paths still work.

For native metric V2 weights, keep `metric`, `hypersim` or `vkitti` in the
filename. Depth outputs are normalized for display and masking, including
when you use metric weights.

- [Depth Anything V2](workflow/Depth%20Anything/Depth%20Anything%20V2.json)
  and [Depth Anything 3](workflow/Depth%20Anything/Depth%20Anything%203.json)
  return **Depth**, **Mask** and **Cutout** at the original image size, plus
  **Width** and **Height**. Choose **Auto foreground** or set **Depth range**
  from far (0%) to near (100%). Adjusting the mask reuses the prediction
  while it is cached. Black, white, gamma, edge refinement and depth inversion
  affect only the depth map. DA3 also offers exposure correction, long or
  short side resizing and three depth scales.
- [Video Depth Anything](workflow/Depth%20Anything/Video%20Depth%20Anything.json)
  accepts a video file or a sequence of frames. It uses one depth range
  across the clip and returns depth frames, mask frames, FPS and frame count.
  Choose a video in the example, then use **Build Video** to preview or export
  the depth sequence at the source frame rate.

## Qwen Image 2.1 Turbo

The Diffusion category includes a local text-to-image workflow for the Qwen
Image 2.1 Turbo INT8 ConvRot checkpoint. Use SpaghUI's CUDA PyTorch
environment on a BF16-capable NVIDIA GPU. Install the optional dependencies
once in that environment.

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

The runtime configurations and tokenizer are in `spaghui_app/diffusion/assets/qwen-image-2.1/`.
The project's root `models/` directory holds model weights and inference engines.
On Windows it can be a directory junction pointing to a model library on another
drive. The runtime assets come from the [Qwen release](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/tree/066a07d).

**Load Diffusion Model**, **Load Text Encoder**, and **Load VAE** list the files
in their respective local and [shared model directories](#shared-model-directories).
Use **Browse** to select a checkpoint elsewhere. The bundled workflows look for these files by default.

- `models/diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors`
- `models/text_encoders/qwen3vl_8b_int8_convrot.safetensors`
- `models/vae/qwen_image_2.1_vae_bf16.safetensors`

Drop `workflow/Qwen Image 2.1 Turbo - KSampler.json` onto the canvas and press
**Run**. The workflow uses the separate diffusion model, text encoder, and VAE
loaders. **KSampler** accepts compatible
Qwen Image 2.1 ConvRot checkpoints, and offers Euler, Euler ancestral, Heun,
and configurable steps, CFG, scheduler, and denoise. **Turbo** reproduces
the original eight-step Euler preset at full denoise. **Beta**, **Normal**,
and the other schedules are available for workflows using different settings.
Connect negative conditioning when CFG differs from 1. The **Seed** node can
fix the seed, randomize once, randomize on every queued job, or reuse the last
queued seed. Pause and Stop are checked during denoising.

For image-to-image, connect **Load Image → Qwen VAE Encode → KSampler → Qwen
VAE Decode → Preview Image**. Connect **Load VAE** to both VAE nodes and set
**Denoise** to a partial value such as 0.55. **Qwen VAE Encode** preserves
the alpha channel in the input and center-crops each side to a multiple of
32 pixels. The encoder weights are loaded on demand.

**Resolution Calc** calculates width and height from 0.1–2.5 megapixels and
a preset or custom aspect ratio. It also outputs a dimension label and an
image showing the resulting proportions. Select divisibility by 32 or 64
for **Qwen Empty Latent** or to resize an input before **Qwen VAE Encode**.

### Krea 2 Turbo

Use the same loaders, Qwen Text Encode, Qwen Empty Latent, KSampler and Qwen
VAE Decode with the Krea 2 Turbo checkpoint set. SpaghUI selects the model
family from the checkpoint structure.

- `models/diffusion_models/Krea2_Turbo_convrot_int8mixed.safetensors`
- `models/text_encoders/qwen3vl_4b_fp8_scaled.safetensors`
- `models/vae/qwen_image_vae.safetensors`

Set KSampler to **Euler**, **Simple**, **8 steps**, **CFG 1**, and
**Denoise 1** for text-to-image. At CFG 1 only the positive prompt is evaluated.
Qwen VAE Encode uses RGB and produces 16-channel latents with this VAE.
Compatible Krea 2 LoRAs can be applied with **Model Only LoRA Stack**.

#### Krea 2 FP8 and FP8 Scaled

Open [Krea2-turbo-int8](workflow/Krea2/Krea2-turbo-int8.json) and use
**Load Diffusion Model** to select a checkpoint from `models/diffusion_models/`. Keep the text encoder, VAE and
connections above.

- **Turbo** — `krea2_turbo_fp8.safetensors` or `krea2_turbo_fp8_scaled.safetensors`
- **Raw** — `krea2_raw_fp8_scaled.safetensors`

The sampler settings above are for Turbo. For Raw, use the sampling settings
recommended for that checkpoint. SpaghUI keeps FP8 weights packed and respects
each layer's scale and precision settings. On compatible GPUs, Comfy Kitchen
accelerates eligible matrix multiplications. Dynamic VRAM accounts for the
temporary memory needed for both FP8 and BF16 operations.

### Model Only LoRA Stack

Connect **Load Diffusion Model → Model Only LoRA Stack → KSampler**. The LoRA
picker searches `models/loras/` and its subfolders. Use **Browse…** for a
`.safetensors` file elsewhere.

Each row has a strength from −1 to 2 and can be enabled, moved, or removed.
Companion images and trigger TXT files share the LoRA filename stem. If no TXT
provides triggers, the node looks for them in Safetensors metadata. The trigger
field can override or clear the detected text. Connect **Triggers** to **Text
Append** to include the words in the input of **Qwen Text Encode**.

The runtime supports standard low-rank Safetensors adapters for Qwen Image 2.1
and Krea 2, including Krea 2's original layer names and Diffusers PEFT names.
It keeps the base checkpoint quantized and reuses the active adapter weights
across runs while they fit in VRAM.

The diffusion, text encoder and VAE loaders default to **Dynamic VRAM** in
**Memory mode**. Set **VRAM budget (GiB)** to 0 to use the available GPU memory,
or enter a smaller working-set target. With an automatic budget, components that fit load directly onto the GPU.
Components that exceed the budget keep CPU backing for the packed weights
and transfer layers to the GPU as they execute. LoRA factors follow their
associated layers. Models that fit remain resident across denoising steps.
Before a large VAE operation, inactive components release their GPU memory
to leave room for intermediate image tensors.

**Full GPU** loads the complete component onto the GPU. **RAM budget (GiB)**
limits process RAM, with 0 using available system memory. Inactive components
can be released to recover RAM. Text encoder weights are released after
encoding, and a bounded RAM cache reuses unchanged prompt embeddings.

Dynamic VRAM supports Qwen Image 2.1, Krea 2 and SeedVR2, including their VAE
nodes. The console reports the resident weights for each component. Layers
that are offloaded require transfers over PCIe. Shared tensors, an active
layer and image activations must still fit on the GPU. Activation checks use
estimates, and actual allocations depend on resolution and CUDA kernels.

### SeedVR2 7B INT8 image upscaling

Open `workflow/SeedVR2/SeedVR2 7B INT8 Image Upscale.json`, then drop an image
onto **Load Image**. The workflow uses these local checkpoints.

- `models/diffusion_models/seedvr2_7b_int8_convrot.safetensors`
- `models/vae/seedvr2_ema_vae_fp16.safetensors`

The workflow resizes the input to 400% with Lanczos and pads it to multiples of
16. **SeedVR2 VAE Encode (Tiled)** supplies both **Apply SeedVR2 Conditioning**
and **KSampler**. The sampler uses Euler, Simple, one step, CFG 1 and Denoise 1.
**SeedVR2 VAE Decode (Tiled)** decodes the result. **Post-Process SeedVR2 Output**
crops the padding, restores the reference alpha and offers Lab, Wavelet and
AdaIN color correction. Image Comparer, Preview Image and Save Image receive
the result. The VAE defaults are 512-pixel tiles and 128-pixel overlap. The
SeedVR2 nodes operate on still images and each image in a batch independently.
The shared image size limit is 40.96 megapixels. Individual nodes may have lower limits.

### Preview cache and job queue

**Run** queues a snapshot of the workflow. Open **Queue** to see the active job,
pending jobs, and recent history. The active job shows estimated overall
progress and the current node. KSampler and the tiled SeedVR2 VAE also report
progress within the node. Use **Completed** to filter the history and
**View result** to inspect a completed job. You can send a pending job to the front or
cancel it individually. **Clear pending** cancels waiting jobs. **Stop all**
also stops the active job at its next interruptible point. **Clear history**
removes completed and cancelled entries from the panel. Saved files and
cached previews remain available. Set **Runs** to queue repeated copies. The
**Seed** node controls whether each job uses a fixed or random seed.

**Preview Image** keeps the latest image or batch in `cache/previews/`. Click a
thumbnail to view that image and use the arrows to browse the batch. The PNG
button exports the selected image in its original dimensions from the cache. **Auto
Cached Preview** also exposes Image and Mask outputs. **Frozen cache** uses
the stored image and mask and skips upstream processing. With **Live / cached
fallback**, a disconnected image input falls back to the stored image. Paste
an image or clear the entry from the node. The cached PNG from a workflow run
keeps the workflow metadata.

The `cache/` and `tmp/` folders are at the project root. Preview files persist
between launches. `tmp/` holds intermediate files, including staged exports.
Final exports are saved to `data/outputs/`. When you stop a batch, SpaghUI
keeps files from completed items and discards unfinished temporary exports.

**Image Batch** loads the selected folder in ascending, descending, or random
order. The count button shows how many supported image files are available,
including subfolders when enabled. **Single image** loads one image by its
1-based position in the selected order. **Listen Audio** plays a connected
audio result in its node. Drag a
saved workflow from **Workflows** onto the canvas to open it, or onto a folder
or the parent arrow to move its file. The **Export** menu
downloads the current workflow as JSON or captures the visible canvas as a
PNG with the workflow embedded. Drag an image exported with workflow metadata
onto the canvas to reopen its graph.

## Source files

- `app.py` launches SpaghUI.
- `spaghui_app/` contains the server, shared Python code, diffusion runtime, and `web/` editor.
- `nodes/<type>/` contains each node's definition, processing code, and assets.
- `spaghui_app/build_engine.py` builds TensorRT engines from ONNX models.
- `000-dev/` holds local development files and benchmarks and is ignored by Git.

The 11-stage refactor moved code from [server.py](spaghui_app/server.py)
and [app.js](spaghui_app/web/app.js) into 21 Python modules and 28 JavaScript
files. The table links to the main entry points for each task.

| Area | Source |
| --- | --- |
| HTTP requests and media | [HTTP handler](spaghui_app/http_handler.py), [media routes](spaghui_app/media_routes.py), [native file pickers](spaghui_app/media_picker.py) |
| Workflows and sessions | [Workflow routes](spaghui_app/workflow_routes.py), [private fields and protected saves](spaghui_app/workflow_privacy.py), [browser sessions](spaghui_app/web/workflow-session.js) |
| Graph execution | [Indexing](spaghui_app/workflow_index.py), [traversal](spaghui_app/graph_traversal.py), [inputs](spaghui_app/graph_inputs.py), [evaluation](spaghui_app/graph_evaluation.py), [cache](spaghui_app/graph_cache.py) |
| Queue and results | [Job submission](spaghui_app/web/run-submission.js), [workflow runner](spaghui_app/workflow_runner.py), [batch previews and file saving](spaghui_app/run_outputs.py) |
| Canvas and nodes | [Selection](spaghui_app/web/graph-selection.js), [connections](spaghui_app/web/graph-wires.js), [history](spaghui_app/web/graph-history.js), [node rendering](spaghui_app/web/node-renderer.js), [extension API](spaghui_app/web/node-extensions.js) |
| Models and previews | [Model folders](spaghui_app/model_directories.py), [loaders](spaghui_app/web/model-controls.js), [LoRA stacks](spaghui_app/web/lora-stack.js), [media previews](spaghui_app/web/media-preview.js) |

### Automated checks

[GitHub Actions](https://github.com/orion4d/SpaghUI/actions/workflows/tests.yml)
runs the [CPU test workflow](.github/workflows/tests.yml) on pushes to `main`
and on pull requests. It installs SpaghUI on Ubuntu with Python 3.13, runs
the [unit tests](spaghui_app/tests), checks JavaScript syntax and exercises
the [editor in Chromium](scripts/test_editor.py).

The browser opens and serializes the example workflows and tests editing,
undo, previews, queue controls, MaskPro access, MetaPrompt, MCP Live and
session recovery. The CPU suite uses no model weights. See the
[latest test results](https://github.com/orion4d/SpaghUI/actions/workflows/tests.yml)
for each commit and the [local checks](docs/PUBLISHING.md#checks) for optional
CUDA tests with your own weights.

The [release workflow](.github/workflows/release.yml) runs manually. After
the checks pass, it builds the Windows ZIP and SHA-256 checksum for review.
Each packaged ZIP contains its own generated `MANIFEST.sha256`. Publication
is a separate step described in the [publishing guide](docs/PUBLISHING.md).

## Adding a node

Create a directory directly under `nodes/`. Its name must be a valid Python
identifier. Saved workflows use that identifier as the node type. Export a
`NODE` definition from the package, for example in `nodes/invert/__init__.py`.

```python
from PIL import ImageOps

from nodes import Node


def process(params, image):
    result = ImageOps.invert(image.convert("RGB"))
    result.putalpha(image.getchannel("A"))
    return result


NODE = Node("Invert Colors", "◒", "Image", process)
```

By default, a node takes an RGBA image and returns one. The `ports` declaration
matches the argument order of `process` after `params`. Use `NumberField` in
`fields` for numeric settings, and read them with `NODE.number(params, "key")`.
The definition supplies both the field displayed on the node and server-side
validation. Restart the server and reload the browser to load the new node.

### Custom node controls

Put the optional browser module in `nodes/<type>/web/index.js`. SpaghUI loads
it with the node. Distribute the entire `nodes/<type>/` folder. Modules can use
relative imports and load their own CSS or images from that `web/` folder, for
example with `new URL("./style.css", import.meta.url)`.

This example adds a control for a Boolean field named `enabled` declared in
`NODE.fields`.

```js
export const replaceFields = true;

export function render(container, { params, isConnected, setParam }) {
  const label = document.createElement("label");
  const toggle = document.createElement("input");
  toggle.type = "checkbox";
  toggle.checked = params.enabled;
  toggle.disabled = isConnected("enabled");
  toggle.addEventListener("change", () => setParam("enabled", toggle.checked));
  label.append(toggle, " Enabled");
  container.append(label);
}
```

By default custom controls appear alongside the standard fields.
`replaceFields = true` hides the standard fields and keeps the connection
ports. SpaghUI calls `render` again when it redraws the node. The `params`
argument is a snapshot of its current field values. Use `setParam` with a
declared field and a JSON value to update the workflow and record an undo
step. A linked field takes its value from the upstream node.

### Autonomous node packs

A folder may export a `NODES` dictionary instead of a single `NODE`. Its keys
are stable node type identifiers; its values are `Node` definitions:

```python
NODES = {
    "MyImageTool": Node("My Image Tool", "*", "My Pack", process),
    "MyOtherTool": Node("My Other Tool", "*", "My Pack", other_process),
}
WEB_MODULES = {"MyImageTool": "image-tool.js", "MyOtherTool": "other-tool.js"}
```

Keep browser modules and their relative assets in the pack's `web/` directory.
Without a `WEB_MODULES` entry, the default module is `web/index.js`.
Export an optional `ROUTES` object from `node_extensions.Routes` for local HTTP
handlers. Routes are registered only for installed packs. The shared helper
supports GET/POST decorators, JSON requests and JSON/file responses without
requiring ComfyUI's server or aiohttp.

A custom `render(container, context)` also receives `type`, the qualified
`nodeId`, `webURL`, `getEditorState()` and `setParams(changes)`. Use the last
method to commit multiple fields as one undo step from an external editor.
Updates remain associated with the owning node after a redraw or tab change,
and connected fields keep their upstream value. `getEditorState()` reads cached
input images and package UI metadata without re-running the graph. These
snapshots are stored under the root `cache/node-editors/` directory.

#### Submitting a workflow

Use `await context.submitWorkflow()` when your extension needs confirmation
from the queue. The promise resolves with `{ id, state }` as soon as the server
accepts the job. Execution continues in the background and can still fail.
The promise rejects if the node is no longer in the active tab, validation
fails, or the request fails.

```js
async function start(context) {
  try {
    const { id, state } = await context.submitWorkflow();
    console.log("Job", id, state);
  } catch (error) {
    console.error("Could not submit workflow", error.message);
  }
}
```

Existing extensions can keep calling `context.runWorkflow()`. Its synchronous
boolean only indicates whether the editor attempted to start a run.
For one-shot commands, SpaghUI applies each field returned in `queuedParams`
only if its current JSON value still matches the submitted value. For a batch,
the last update to each unchanged field wins.

#### Reading the workflow and changing node modes

The context also exposes `getGraphSnapshot()` and `editGraph(operation)` so a
node can drive other nodes, for example a panel that bypasses a branch or a
whole group.

`getGraphSnapshot()` returns a copy of the owning workflow, clusters included:

```js
{
  cacheId, revision,
  nodes: [{ id, path, type, title, name, mode, effectiveMode, x, y,
            ports: [{ key, label, type }], outputs: [{ key, label, type }],
            inputs: { port: { node, port } } }],
  groups: [{ id, path, title, bypassed, x, y, width, height, nodes: [id] }]
}
```

Ids are qualified with their cluster path (`cluster-id/node-id`), as in
`nodeId`. `title` is the custom title or `null`, `name` is the node type name,
`mode` is `null`, `"bypass"` or `"mute"`, and `effectiveMode` also reflects a
bypassed group. Call it again after a change: `revision` increases with every
undo step.

`editGraph` accepts two operations and returns `false` when a target is unknown:

```js
editGraph({ action: "mode", targets: ["sampler", "cluster-id/decode"], mode: "bypass" }); // or "mute" or null
editGraph({ action: "groupBypass", group: "group-id", bypassed: true });
```

Each call is one undo step and clears the results of the affected nodes.
Cluster ports cannot change mode. The graph structure itself (nodes, links)
stays read-only.

A `Node.prepare_queue(params)` callback may return changes to declared fields
when a job is queued. SpaghUI keeps the changes in that job's workflow snapshot
and returns them to the editor. Use it for controls such as prompt list seeds.

The bundled packs are:

- `nodes/orion4d_metaprompt/`: MetaPrompt, MetaPrompt Ollama, Image To Prompt Ollama.
- `nodes/orion4d_textmakerpro/`: TextMakerPro with its full editor and effects.
- `nodes/orion4d_layer_manager/`: Layer Manager, Interactive Crop, Paste Cropped
  Image, Fill / Gradient Generator and Drop Shadow.

To disable a pack, move its whole folder outside `nodes/` or remove it, restart
SpaghUI and reload the browser. Its nodes, web assets and routes disappear
together. Keep user presets and rendered images if they are still needed.
