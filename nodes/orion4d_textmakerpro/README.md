# Orion4D TextMakerPro for SpaghUI

An autonomous adaptation of Orion4D_TextMakerPro with its full canvas editor:
text, shape and image layers, transformations, effects, custom fonts, saved
creations, transparency and PNG rendering.

Use Open TextMakerPro, edit the composition, then Apply to node. Settings and a
reference to the rendered PNG are saved in the workflow. Outputs are Image,
RGBA and Alpha. A saved creation can also be loaded from the node's selector.

- web/: standalone editor, native node controls and effects.
- fonts/: add supported font files here, then refresh the editor.
- text_creations/: saved JSON creations and companion PNGs.
- rendered_images/: PNGs applied to nodes.

The last two folders contain user data and are excluded from Git. Keep the
rendered PNGs when transferring workflows which reference them.

Move or remove this entire pack folder outside nodes and restart SpaghUI to
disable the node, its editor and its routes. No additional ComfyUI installation
is required.

Canvas width and height are numeric node fields. Transparent background is a
checkbox and Background hex is an editable color field. Connecting a field
uses the upstream value and disables manual editing of that field. The editor
opens with the resolved dimensions and background, and follows upstream
changes while it remains open. Resolutions, Resolution Calc and Color Wheel
controls can be read without running a generation.

Apply saves the transparent layer artwork separately from the background.
Normal execution uses the current canvas dimensions and background settings,
including connected values. Reopen and apply the editor to update an older
render that already contains a baked background. If the requested dimensions
change after applying, the saved raster is resized to the new canvas; reopen
the editor to re-render the text and effects at those dimensions.

Use Clear to reset the current artwork. Select a saved creation and click Load.
Save writes a named JSON creation and its PNG into this pack's text_creations
folder; Refresh updates the list and Delete removes the selected named files.
The node displays the absolute creation folder. Apply to node uses an internal
rendered_images PNG; it does not create a named saved creation until Save.
