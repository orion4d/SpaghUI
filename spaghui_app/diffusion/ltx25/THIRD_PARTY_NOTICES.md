# LTX-2.5 — source and model notices

This backend implements native audiovisual inference in SpaghUI. It does not
require a ComfyUI, Diffusers or LTX-Core runtime.

Architecture and checkpoint format reference: Lightricks/LTX-2,
commit `c3a7efb18256cba2d76cc32f5b47811d7c9ad642`.
The reference inference code is Apache-2.0; see
https://github.com/Lightricks/LTX-2/tree/c3a7efb18256cba2d76cc32f5b47811d7c9ad642
and the Apache-2.0 licence text in `licenses/Apache-2.0.txt` at the
SpaghUI repository root.

ComfyUI reference for checkpoint layout, conditioning and workflow behaviour:
https://github.com/Comfy-Org/ComfyUI/tree/e9046258e6b3b08f4b22e7b1cd6c99dca31b6d69.
ComfyUI is not bundled or imported by this backend. The existing separately
installed `comfy-kitchen` package provides optional accelerated tensor kernels
and retains its own licence.

Model weights are not included. They are distributed separately by Lightricks
at https://huggingface.co/Lightricks/LTX-2.5 under the model terms applicable to
those files. The application source licence does not grant rights to the
model weights. Check the model licence before downloading, redistributing or
using the models, particularly for commercial use.
