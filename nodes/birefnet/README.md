# BiRefNet for SpaghUI

A standalone **BiRefNet Remove Background** node, in **Image → Background removal**.
Copy this folder into `nodes/` and restart SpaghUI to enable it. Move the folder
outside `nodes/` and restart to disable it. No core application changes are needed.

## Models

The selector reads existing `.safetensors` weights from `models/BiRefNet/`,
from the model root, and from an existing `models/RMBG/BiRefNet/` installation.
The `models` folder can be a Windows junction. **Browse** or the path field can
select a model anywhere on disk. Relative paths are resolved under `models/`.
No weights or code are downloaded at runtime, and nothing is written to the
models directory. If no file is selected, the first local model is used,
with BiRefNet-general preferred.

Supports the full Swin-L and Lite Swin-T checkpoints supplied by
[1038lab/BiRefNet](https://huggingface.co/1038lab/BiRefNet/tree/main), including
General, Portrait, Matting, HR, HR-matting, 512x512, Dynamic, Toonout,
Lite, Lite-2K, Lite-matting and Lucida. Architecture detection uses tensor shapes,
not filenames. The bundled code loads safetensors strictly and does not execute
Python code from the model directory.

## Controls and outputs

- **Resolution:** Auto uses 512 for the 512x512 model, 2048 for HR/2K models,
  and 1024 otherwise; named files should keep these variant names for Auto.
  The input is resized to a square for inference, then the mask is restored to
  the original image dimensions.
- **Device / Precision:** Auto uses CUDA + FP16 when available, otherwise CPU +
  FP32. CPU does not support FP16. Choose FP32 if a model produces non-finite values.
- **Keep on GPU:** off by default. Weights remain cached on CPU between images;
  enabling this keeps them on the GPU. **Release model** clears the cache.
- **Invert mask:** extracts the background instead of the foreground.
- **Image:** original RGB pixels with the inferred alpha, as RGBA.
- **Mask:** grayscale L image, white for the retained area, black for transparency.
  Existing input alpha is preserved by multiplying it with the predicted mask.
- Image batches use SpaghUI's normal sequence processing, one image at a time.

## Dependencies

From the SpaghUI project root:

```powershell
.\.venv\Scripts\python.exe scripts/update_dependencies.py
```

All dependencies are declared in the root requirements.txt.
Torchvision must match the installed PyTorch build. Transformers and ComfyUI
are not required by this node. The full and Lite architectures are bundled under
`vendor/` with the original MIT license and source hashes in `SOURCES.json`.
They are adapted for offline inference and modern PyTorch versions.
