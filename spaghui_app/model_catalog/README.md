# Native Model Manager catalogue

This directory is the internal, version-controlled SpaghUI catalogue. It is not
a remote registry. Adding native model support requires adding or updating the
corresponding family JSON in this directory in the same contribution.
A new supported architecture, quantization or checkpoint format must update the
catalogue at the same time as the renderer. The catalogue is a static, reviewed list, not a runtime model detector.
Checkpoints, text encoders, VAEs and upscalers must match the native engine.
LoRAs are the exception: list all official LoRA files published in the
curated family repositories; inclusion does not guarantee compatibility with
every checkpoint or that every adapter feature is supported.

## Family manifest

Each JSON has:
- `id`: stable family ID, `title`: visible label, `category`: Image, Video,
  Upscale or Segmentation.
- `assets`: model-file records. A shared record may be repeated verbatim in
  multiple manifests; the manager deduplicates by ID and folder/filename.
- `bundles`: named compatible sets of asset IDs. Give different quantizations
  or model editions separate bundles, sharing compatible encoders and VAEs.
- Optional `workflow_fields`: map additional loader node types to a
  parameter-name → canonical model-folder mapping. Generic diffusion, text,
  VAE and LoRA loaders are already handled.

Asset fields:
- `id`, `folder`, `file`: required. The filename is relative to the existing
  model_paths search directories. Use the actual workflow filename; never use
  absolute paths or traversals.
- `url`: required, direct Hugging Face resolve URL pinned to a 40-character
  commit. Prefer Comfy-Org or the original publisher. Where the required
  layout is missing, a specific Hugging Face conversion may be included
  with its actual publisher, licence and revision. Keep the upstream
  filename whenever possible. Do not list local files, placeholder links,
  executables or credentials.
- `format`: optional searchable description for precision or packing that
  is not clear from the filename.
- `publisher`: required, Hugging Face organisation or user name, exactly
  matching the owner of the source repository. This is curated metadata, not
  an automatic verification of the account's identity.
- `source`, `license`: the Hugging Face repository and applicable terms.
  `gated`: set true when access approval/token is required.
- `bytes`, `sha256`: exact LFS object size and SHA-256 if available.
  Use Hugging Face repository metadata or resolve HEAD headers; never invent
  values.
- `allow_trailing` defaults to false. Set it to true only for a Safetensors
  text encoder whose native reader accepts extra bytes after the tensors.
  Provide both `bytes` and `sha256`. The exception is bound to the exact file
  contents, including when downloaded via Direct URL under another name.
- `aliases`: optional known byte-identical local filename aliases; never use
  aliases for different weight variants.
- `note`: optional variant-specific requirement.
- `workflow_group` groups alternatives by model, size and role within one
  loader folder. Give compatible variants the same stable label. Keep
  different architectures, scales and audio/video roles separate. Omit
  this field for LoRAs and components with no alternatives.
- `suggest_for` lists legacy workflow filenames for which this asset and
  its group can be offered as alternatives. These names do not establish
  file identity and never count as installed aliases.

Every bundle must reference assets declared by its own family. Asset names,
aliases and suggested legacy names must resolve to a single ID within each
folder. A malformed family is skipped with a warning so other families remain
available.

The Catalogue displays each family once, with collapsible Checkpoints, Text
encoders, VAEs, LoRAs and Upscalers sections where applicable. All official
files remain visible, including already installed files marked Installed.
The Installed tab lists all local/shared files, including manually obtained
weights; files outside the curated catalogue never become catalogue entries. Direct URL remains
available for files outside the curated catalogue. Selecting a different
official variant may require changing the file selected in the workflow.

## Catalogue scope

The manifests describe native model families. Shared encoders and VAEs
use the same ID and record in each relevant family. Each checkpoint has a
bundle with the matching components. Bundles are presets, and alternative
encoders and VAEs are also directly selectable.

| Family | Checkpoints | Other components |
| --- | --- | --- |
| BiRefNet | HR and Lite | Dedicated BiRefNet folder |
| FLUX.2 Klein | 4B and 9B BF16, FP8, INT8 ConvRot and NVFP4, plus Base BF16 and FP8 | Qwen3 4B or 8B, FLUX.2 VAE |
| Ideogram 4.6 | BF16, INT8 ConvRot | Qwen3-VL 8B, FLUX.2 VAE |
| Kandinsky ImageSR 2.0 | Original 4B BF16 | Matching BF16 VAE, 1× / 2× / 4× |
| Krea 2 | Raw and Turbo BF16, scaled FP8, INT8 ConvRot and INT4 W4A4, plus Turbo FP8 | Qwen3-VL 4B, Qwen Image VAE |
| LTX-2.5 | Distilled BF16 and INT8 ConvRot | Gemma4 with projection, audio and video VAEs, spatial x2 |
| MiniMax H3 | Pruned FL2VA and Ref2VA BF16, scaled FP8, INT8 ConvRot, W6A8 and mixed W4A8 | Qwen3-VL 32B BF16, INT4/INT8 ConvRot or NVFP4 AWQ, FP16/INT8 video and FP32 audio VAEs |
| MOSS Image | Base and SFT BF16 and INT8 ConvRot, plus mixed SFT NVFP4 | Qwen3.5 9B, small FLUX.2 VAE |
| Qwen Image 2.1 | Base and Turbo INT8 ConvRot | Qwen3-VL 8B, Qwen 2.1 VAE |
| RelayVSR | x2 and x4 INT8 ConvRot | Matching Flash VAE |
| SeedVR2 | 7B and 7B Sharp FP16 and INT8 ConvRot | EMA VAE |
| Wan 2.2 | TI2V 5B FP16, INT8 ConvRot and FastWan Full Attention BF16 | UMT5 XXL FP16, scaled FP8 or INT8 ConvRot, Wan 2.2 VAE |
| Z-Image | Base and Turbo BF16 and INT8 ConvRot, plus Turbo FP8, NVFP4 and W4A8 | Qwen3 4B, Flux AE |

The Qwen 2.1 sampler builds fused gate/up projections with ConvRotLinear.
A dense text encoder does not imply support for dense transformer weights.
H3 requires pruned checkpoints with the AdaLN table. RelayVSR requires
a single-file generator with conditioning and matching scale metadata.
Model precision alone cannot establish compatibility. The catalogue is
tested offline. Rendering with individual weights needs separate validation,
particularly for community conversions, fused projections and quantized
kernels. Follow the publisher's sampling recommendations for each variant.

The 32 existing LoRAs remain listed separately. Choose the correct base
model for each adapter. Inclusion does not imply support for every adapter
feature or architecture, especially Wan 14B and Animate.

## Download behavior

The background worker stages each download in a unique .part file next to
its destination. Existing matching-size files are skipped. The server checks
the destination shown at confirmation against the current model paths.
If the destination has changed, refresh the catalogue and confirm again.

If a same-name file has the wrong size or an invalid header, a download to
an empty destination leaves the other copy untouched. Replacing a file at
the selected destination requires explicit confirmation of that exact path.
The old file stays in place during transfer and verification. The worker
temporarily moves it to a unique backup in the same directory and checks
the actual file ID, size and modification time before installing the verified
download. The destination may be briefly absent. Neither installation nor
rollback overwrites a file saved concurrently.
If the file changed, cancel the job and confirm again. Manual and bundle
downloads cannot authorize replacement. Only complete files with the expected size,
a structurally valid safetensors header (when applicable), and a matching
catalogue SHA-256 (when provided) are published.

You can issue commands for several files in succession. Controls for each
file are disabled until its request finishes. Interrupted jobs return paused
after restart. Until a replacement finishes or is cancelled, its saved size
helps identify conflicts at the same path for the same catalogue source.
Resume uses HTTP Range
only when the source provides a validator. If the origin ignores Range, the
partial file starts over. A Hugging Face read token is held in the server
session only. The manager does not load or execute weights.

The Installed tab lists recognised weight-file extensions from existing
model_paths categories; it does not assert that every local file is compatible.

**Settings → Workflow session → Skip model checks when dropping a workflow**
is off by default and saved in the browser. Enable it to skip automatic checks
when dropping a workflow JSON, an image containing a workflow or a workflow
from the library. Opening a file normally and using **Models → Current workflow**
still work.

When drop checks are enabled, a nonempty file that differs in size from the
catalogue does not open the manager on its own. **Current workflow** still
shows the warning and offers alternatives. Missing files, empty files and
safetensors files shorter than the minimum 10-byte header still open the manager.
This is a size check and does not verify the contents of the weights.

Current workflow checks known loader fields and selected LoRA stack items.
It lists the requested file first, followed by alternatives from the same
group. Use **Apply to workflow** to assign an installed alternative. For
downloads started here the same action is available on the completed job in
Downloads while the originating graph is open. After a reload, open Current
workflow again to see available choices.

Confirm the file and affected nodes before applying. This updates only the
matching loader fields in the current graph. One canvas undo restores all
affected selections. The manager preserves sampling parameters, LoRA
strengths and disabled rows. Review sampling settings when changing editions,
especially Base and Turbo. No graph change occurs on download alone.

Other custom-node file parameters can be added via workflow_fields. Fixed
directory loaders, runtime connections and unsupported fields remain manual.

Files with restricted metadata may lack a size and digest. In that case
the manager cannot identify a non-empty local namesake by size. The Size
button uses the configured session token for an on-demand request. Opening a view never hashes local models or requests remote catalogue data.

## Removing an installed file

**Installed** lists local and shared copies separately. **Remove** permanently
deletes only the file at the path you confirm. It bypasses the recycle bin.
Workflows are left unchanged and may need a different loader selection.
A second copy can become the default when you remove the first one.
Hard links are listed separately but counted once in the total size.
Removing a link refreshes the list. An alias cannot hide the regular file.

Remove checks the file again after moving it to a temporary name in the
same directory. Storage must provide file IDs and exclusive rename support.
If recovery cannot restore the original path without overwriting a file,
the previous copy is kept as `.spagh-<id>.bak` in that directory. Check for
these backups after an interrupted replacement. Before removing a file the
manager saves its path and identity in a local recovery record. When the
download manager next starts, it restores a staged file only if the identity
matches, the directory is still configured and the original name is free.
If recovery fails, check the warning and keep both copies until identified.

Refresh the list if the file or model paths have changed. Finish queued runs
and finish or cancel any pending download targeting the same file first.

## Local checks and recovery

When several paths share a filename, the catalogue lists them and marks the
first path SpaghUI would use for that filename alone as **Priority**. An
explicit loader path can select another file. If no path matches the bare
filename, select a full path in the loader.

Installed indicates a matching name and expected file size. The catalogue
also recognises files in subfolders. The workflow check uses the exact path
required by each loader. If a file is elsewhere, use Apply to workflow or select it in the loader.
The Qwen 2.1 directory loader needs its files directly inside the component
folders. Current workflow can download a separate copy there while keeping
the one in a subfolder. For a custom models root, check the exact path shown.
Direct URL checks the chosen destination and never replaces an existing file.
The manager does not overwrite saved workflow files. A dynamic input can only be
checked at run time. The editor shows a partial-check warning in that case.

If a damaged local file takes precedence over another copy, the catalogue
reports the conflict. Apply to workflow can select the other copy explicitly.
The loader keeps its usual search order until you change its selection.

For catalogue namesakes without a reference size, the manager checks the
Safetensors header prefix before showing Unverified. Personal files outside
the catalogue have no verification badge. Format and size warnings remain
visible. A size match alone cannot establish file integrity.

Fresh downloads with a catalogue digest are hashed during transfer. Resumed
files and replacements with a digest are read back before publication.
Trailing data requires a matching catalogue entry with `allow_trailing`.
A rejected resume (HTTP 416) or failed integrity check offers Restart download
with confirmation. The saved partial is kept until the fresh transfer starts. If publication fails, the manager can retry installation from the
verified partial file after rechecking it. On Linux and macOS, if hard links
are unavailable the manager tries an exclusive rename. If the storage
supports neither operation, the verified partial file stays in place.

When a saved history contains bad
entries, the original is backed up and valid entries are recovered whenever
the history can still be parsed.
