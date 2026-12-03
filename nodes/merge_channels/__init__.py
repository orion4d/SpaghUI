from local_nodes import define


from PIL import Image
from raster import require_same


def process(*images):
    images = [image for image in images if image is not None]
    if not images:
        raise ValueError("Relie au moins une image.")
    require_same(*images)
    planes = [channel for image in images for channel in image.split()]
    if len(planes) == 1:
        return planes[0]
    if len(planes) == 2:
        planes.append(Image.new("L", images[0].size))
    mode = "RGBA" if len(planes) >= 4 else "RGB"
    return Image.merge(mode, planes[:len(mode)])


NODE = define(__file__, process)
