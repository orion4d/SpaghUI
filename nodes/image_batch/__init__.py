import re
from pathlib import Path
from random import shuffle

from graph_values import Series
from image_folders import DIRECTORY_FIELDS, image_directory, is_image_file, open_image
from utility_fields import choice, control, flag, utility


ORDERS = (("ascending", "Alphanumeric ascending"), ("descending", "Alphanumeric descending"), ("random", "Random"))
SELECTIONS = (("batch", "Batch"), ("single", "Single image"))
DIGITS = re.compile(r"([0-9]+)")


def batch_folder(directory, path):
    if directory is not None and not isinstance(directory, Path):
        raise ValueError("Connect a single directory.")
    return image_directory(directory, path)


def folder_images(folder, include_subfolders):
    if not include_subfolders:
        return [file for file in folder.iterdir() if is_image_file(file)]

    def scan_error(error):
        raise error

    files = []
    for base, directories, names in folder.walk(on_error=scan_error):
        directories[:] = [name for name in directories if not (base / name).is_junction()]
        files.extend(file for name in names if is_image_file(file := base / name))
    return files


def alphanumeric_key(path):
    parts = tuple(tuple(int(piece) if index % 2 else piece
                        for index, piece in enumerate(DIGITS.split(part.casefold()))) for part in path.parts)
    return parts, path.as_posix()


def batch(directory, path, order, include_subfolders, selection, image_number):
    folder = batch_folder(directory, path)
    files = folder_images(folder, include_subfolders)
    if not files:
        raise ValueError("No supported images were found in the selected folder.")
    if order == "random":
        shuffle(files)
    else:
        files.sort(key=lambda file: alphanumeric_key(file.relative_to(folder)), reverse=order == "descending")
    if selection == "single":
        if image_number > len(files):
            raise ValueError(f"Image number must be between 1 and {len(files)}.")
        return open_image(files[image_number - 1])
    return Series(len(files), lambda index: open_image(files[index]))


NODE = utility(
    "Image Batch", "Batches", batch,
    (*DIRECTORY_FIELDS, choice("order", "Order", "ascending", ORDERS),
     flag("include_subfolders", "Include subfolders", socket=False),
     choice("selection", "Load", "batch", SELECTIONS),
     control("image_number", "Image number", "number", 1, socket=False, minimum=1, maximum=None, step=1)),
    (("out", "Images", "image"),), category="Input and Output", editor="image-batch",
    volatile=True, icon="▤", description="Load a folder of images in order or select a single image by its position.",
)
