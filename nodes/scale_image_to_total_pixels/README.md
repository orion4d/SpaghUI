# Scale Image to Total Pixels

A standalone SpaghUI node in **Dimensions → Resize**.

Connect an image and choose a target from **0.01 to 16 megapixels**. The node
scales both dimensions together without cropping, then rounds each dimension to
the nearest pixel. Like ComfyUI's node, **1 MP means 1024 × 1024 pixels**.

- **Upscale method:** nearest-exact, bilinear, area, bicubic or lanczos.
- **Megapixels:** editable value or a connected number.
- **Image:** resized output. Alpha is preserved; batches are processed per image.

This uses SpaghUI's existing CPU raster functions. It does not require ComfyUI,
PyTorch or additional dependencies.

Copy this folder into `nodes/` and restart SpaghUI to enable the node. Move it
outside `nodes/` and restart to disable it.
