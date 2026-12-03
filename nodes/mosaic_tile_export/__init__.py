from mosaic_tiles import export_fields, grid_fields, tile_image
from utility_fields import choice, slot, utility


NODE = utility("Mosaic: Tile & Export", "Mosaics", tile_image, (
    slot("image", "Image", "image"), *grid_fields(),
    choice("fit_mode", "Fit", "crop", (("crop", "Crop"), ("pad", "Pad"))), *export_fields("tiles"),
), (("out", "Tiles batch", "image"), ("out_folder", "Output folder", "directory")),
    category="Composition", icon="▦", collects=True, run_target=True, volatile=True, uses_checkpoint=True,
    description="Splits one image into a batch of tiles and exports PNG or JPEG files named by row and column.")
