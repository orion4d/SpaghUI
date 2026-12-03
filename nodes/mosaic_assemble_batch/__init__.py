from mosaic_tiles import ASSEMBLY_OUTPUTS, ORDERS, PLACEMENT, assemble, batch_placements, export_fields, export_mosaic, grid_fields
from utility_fields import choice, flag, slot, utility


def process(tiles, rows, cols, order, export, filetype, quality, prefix, folder, *layout, checkpoint):
    size, placements = batch_placements(tiles, rows, cols, order)
    image = assemble(placements, rows, cols, size, None, *layout, checkpoint=checkpoint)
    return export_mosaic(image, export, filetype, quality, prefix, folder)


NODE = utility("Mosaic: Assemble (Batch)", "Mosaics", process, (
    slot("tiles", "Tiles batch", "image"), *grid_fields(), choice("order_mode", "Order", "row_major", ORDERS),
    flag("export", "Export image"), *export_fields("mosaic"), *PLACEMENT,
), ASSEMBLY_OUTPUTS, category="Composition", icon="▦", collects=True, run_target=True, volatile=True,
    uses_checkpoint=True, description="Assembles tiles from an image batch with gaps, overlap and selectable blending.")
