from local_nodes import define


from raster import text_image


def process(text, bold, italic, alignment, color, width, height, position):
    return text_image(text, width, height, color, bold=bold, italic=italic, align=alignment, anchor=position)


NODE = define(__file__, process)
