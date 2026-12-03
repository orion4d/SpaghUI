# Orion4D Layer Manager for SpaghUI

This autonomous pack adapts the five tools in Orion4D_layer_manager:

- Layer Manager: compose up to 20 image/mask layers with transforms, anchors,
  ordering, visibility, opacity and blend modes. Document and layer settings are
  applied from its standalone editor.
- Interactive Crop: edit a crop visually and return its image and coordinates.
- Paste Cropped Image: reinsert the crop into a transparent or colored canvas.
- Fill / Gradient Generator: solid and multi-color gradients, borders and masks.
- Drop Shadow: inner/outer shadows, spread, blur, offsets and background.

Layer Manager exposes the next image/mask pair as existing layers are connected.
The editor uses masked layer snapshots from the latest execution when available.
A connected Load Image can be viewed immediately; run processed inputs once to
provide their current image to the editor.

All image processing uses native CPU image/tensor values, preserves alpha/masks
and respects SpaghUI's 40-megapixel allocation limit.

The folder contains the Python operations, standalone web editors and gradient
and shadow presets. Move or remove the whole folder outside nodes and restart
SpaghUI to disable all five nodes and their routes. Cached editor inputs live in
the disposable cache/node-editors folder at the project root.

Drop Shadow exposes Image and Mask only. Fill / Gradient Generator has no input
sockets. Its parameters and the shadow settings are edited in their apps.
Drop Shadow and Interactive Crop resolve safe input images when opened and keep
their original resolution for accurate coordinates and object scale. A model
is never sampled just to open an editor; Auto Cached Preview can supply its
cached image instead. Refresh Image requests a fresh editor input snapshot.
Native masks use white for opaque and black for transparent.
