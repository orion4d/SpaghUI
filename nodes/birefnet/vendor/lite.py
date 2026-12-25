"""BiRefNet Lite (MIT, ZhengPeng 2024). See LICENSE and SOURCES.json."""

from .full import BiRefNet as _BiRefNet


class BiRefNet(_BiRefNet):
    """Use Swin-T with the same decoder implementation as the full variant."""

    def __init__(self, bb_pretrained=False):
        super().__init__(bb_pretrained=bb_pretrained, lite=True)
