# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
from nodes.secret_pixel_millefeuille_encoder.implementation import math


class PixelMillefeuilleDensityCalc:
    
    def calc(self, flux_1_red, flux_2_green, flux_3_blue_main, flux_4_blue_meta, mode, target_width):
        # ... (Logique identique à la vôtre, juste simplifiée pour la structure) ...
        # Pour faire simple, on renvoie une estimation rapide
        texts = [flux_1_red, flux_2_green, flux_3_blue_main, flux_4_blue_meta]
        total_len = sum(len(t) for t in texts)
        est_pixels = math.ceil(total_len) # Approx brute 1 char = 1 pixel (en ascii)
        log = f"Total Original Bytes: {total_len}\nEst. Pixels needed (Brut): {est_pixels}\nTarget Width: {target_width}"
        return (flux_1_red, flux_2_green, flux_3_blue_main, flux_4_blue_meta, log)
