from image_folders import DIRECTORY_FIELDS, image_files, image_size
from mosaic_tiles import (ASSEMBLY_OUTPUTS, ORDERS, PLACEMENT, assemble, cell, export_fields,
                          export_mosaic, folder_placements, grid_fields)
from utility_fields import choice, flag, number, text, utility
from utility_text import REGEX_TIMEOUT, expression


def place_files(files, rows, cols, order, regex_row, regex_col, base_index, fallback, checkpoint):
    total = rows * cols
    if len(files) < total:
        raise ValueError(f"The grid needs {total} tiles. Found {len(files)} matching image files.")
    if order != "regex_filename_order":
        return {cell(i, rows, cols, order): file for i, file in enumerate(files[:total])}

    patterns = expression(regex_row), expression(regex_col)
    if any(pattern.groups < 1 for pattern in patterns):
        raise ValueError("Each filename pattern must capture the row or column number in its first group.")
    mapping = {}
    for index, file in enumerate(files):
        if index % 32 == 0:
            checkpoint()
        try:
            match_row, match_col = (pattern.search(file.name, timeout=REGEX_TIMEOUT) for pattern in patterns)
        except TimeoutError as exc:
            raise ValueError("The filename regex timed out.") from exc
        if match_row and match_col:
            try:
                row, col = int(match_row[1]) - base_index, int(match_col[1]) - base_index
            except (TypeError, ValueError):
                continue
            if 0 <= row < rows and 0 <= col < cols:
                mapping.setdefault((row, col), file)
    used = set(mapping.values())
    remaining = (file for file in files if file not in used)
    for i in range(total):
        if i % 32 == 0:
            checkpoint()
        position = cell(i, rows, cols, fallback)
        if position not in mapping:
            mapping[position] = next(remaining)
    return mapping


def process(directory, path, pattern, rows, cols, sort, order, regex_row, regex_col, base_index, fallback,
            normalize, width, height, export, filetype, quality, prefix, folder, *layout, checkpoint):
    files = image_files(directory, path, pattern)
    if sort == "name_desc":
        files.reverse()
    elif sort.startswith("mtime_"):
        files.sort(key=lambda file: file.stat().st_mtime_ns, reverse=sort == "mtime_desc")
    mapping = place_files(files, rows, cols, order, regex_row, regex_col, base_index, fallback, checkpoint)
    first_w, first_h = image_size(mapping[(0, 0)])
    tile_size = width or first_w, height or first_h
    sizes = None
    if not normalize:
        sizes = {}
        for position, file in mapping.items():
            checkpoint()
            sizes[position] = image_size(file)
    placements = folder_placements(mapping, tile_size, normalize)
    image = assemble(placements, rows, cols, tile_size, sizes, *layout, checkpoint=checkpoint)
    return export_mosaic(image, export, filetype, quality, prefix, folder)


NODE = utility("Mosaic: Assemble (Folder)", "Mosaics", process, (
    *DIRECTORY_FIELDS, text("glob_pattern", "File pattern", "*.png", maximum=250), *grid_fields(1024),
    choice("sort_mode", "Sort files", "name_asc", (("name_asc", "Name (ascending)"), ("name_desc", "Name (descending)"),
           ("mtime_asc", "Oldest first"), ("mtime_desc", "Newest first"))),
    choice("order_mode", "Order", "row_major", (*ORDERS, ("regex_filename_order", "Filename regex"))),
    text("regex_row", "Row regex", r"r(\d+)", maximum=1024), text("regex_col", "Column regex", r"c(\d+)", maximum=1024),
    number("base_index", "First row / column index", 0, minimum=0, maximum=10, step=1),
    choice("fallback_order", "Fallback order", "row_major", ORDERS),
    flag("enforce_tile_size", "Resize to cell", True),
    number("target_w", "Cell width (0 = auto)", 0, minimum=0, maximum=8192, step=1),
    number("target_h", "Cell height (0 = auto)", 0, minimum=0, maximum=8192, step=1),
    flag("export", "Export image", True), *export_fields("mosaic_from_folder"), *PLACEMENT,
), ASSEMBLY_OUTPUTS, category="Composition", editor="directory", icon="▦", run_target=True, volatile=True,
    uses_checkpoint=True, description="Assembles images from a folder using sequence order or coordinates extracted from filenames.")
