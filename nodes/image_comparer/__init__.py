from graph_values import ImageComparison
from utility_fields import slot, utility


def compare(a, b):
    return ImageComparison(a, b)


NODE = utility("Comparer deux images", None, compare,
               (slot("image_a", "Image A", "image"), slot("image_b", "Image B", "image")),
               (("out", "Comparaison", "comparison"),), category="Entrées et sorties", editor="image-compare",
               terminal=True, icon="◫", description="Compare two full-resolution images with a shared zoom and an A/B divider.")
