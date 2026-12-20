from nodes import Node
from utility_fields import text


TYPES = (("any", "Toute valeur"), ("image", "Image"), ("number", "Nombre"),
         ("text", "Texte"), ("boolean", "Booléen"), ("color", "Couleur"),
         ("audio", "Audio"), ("directory", "Dossier"), ("color_fx", "Effet couleur"), ("lut", "LUT 3D"),
         ("diffusion_models", "Diffusion models"), ("diffusion_model", "Model"), ("text_encoder", "Text Encoder"),
         ("upscale_model", "Upscale model"), ("vae", "VAE"), ("conditioning", "Conditioning"), ("latent", "Latent"))


def identity(params, value):
    return {"out": value}


NODE = Node("Cluster", "⬡", "Utilitaires", identity, ports=(), outputs=(),
            fields={"title": text("title", "Nom", "Cluster", socket=False, maximum=100).field},
            editor="cluster", group="Graphe", preserve_mode=True, preserve_color_model=True,
            description="Regroupe un graphe interne derrière des ports d’entrée et de sortie.")
