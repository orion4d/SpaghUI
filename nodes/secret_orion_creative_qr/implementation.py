# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
import torch
import numpy as np
import segno
from PIL import Image, ImageDraw

def pil2tensor(image):
    return torch.from_numpy(np.array(image).astype(np.float32) / 255.0).unsqueeze(0)

class OrionCreativeQR:
    """
    Générateur 'NeoQR' Artistique V4 (High Precision).
    - Dessin vectoriel corrigé pour une lisibilité maximale.
    - Ratios des 'Yeux' (Finder Patterns) stricts pour plaire aux scanners (Zxing/iOS).
    - Gestion intelligente du Logo.
    """
    


    def create_artistic_qr(self, text, size_px, dot_style, eye_style, dot_color, bg_color, eye_color, border_size, logo_image=None, logo_scale=0.23, logo_margin=2):
        
        # 1. Génération Matrice (High Error Correction)
        try:
            qr = segno.make(text, error='H')
        except segno.DataOverflowError:
            # Let Segno choose a lower correction level only for a capacity error.
            try:
                qr = segno.make(text)
            except segno.DataOverflowError as exc:
                raise ValueError("Text is too long for a single QR code. Shorten it or split it.") from exc

        matrix = qr.matrix
        qr_width = len(matrix)
        qr_height = len(matrix[0])
        
        # Calcul des dimensions
        # On force une bordure interne minimale dans le calcul pour éviter les erreurs de scan
        safe_border = max(1, border_size)
        total_modules = qr_width + (safe_border * 2)
        module_size = size_px // total_modules
        real_img_size = total_modules * module_size
        
        # Canvas
        img = Image.new("RGBA", (real_img_size, real_img_size), bg_color)
        draw = ImageDraw.Draw(img)
        
        # 2. Zone Interdite (Logo)
        forbidden_zone = None
        target_logo_size = 0
        if logo_image is not None:
            target_logo_size = int(real_img_size * logo_scale)
            # Marge en pixels (module_size * user_margin)
            margin_px = logo_margin * module_size 
            center = real_img_size / 2
            half_zone = (target_logo_size / 2) + margin_px
            forbidden_zone = (center - half_zone, center - half_zone, center + half_zone, center + half_zone)

        def is_masked_by_logo(c, r):
            if forbidden_zone is None: return False
            cx = (c + safe_border) * module_size + (module_size / 2)
            cy = (r + safe_border) * module_size + (module_size / 2)
            fx1, fy1, fx2, fy2 = forbidden_zone
            return (fx1 < cx < fx2) and (fy1 < cy < fy2)

        # 3. Helpers de Dessin
        def draw_shape(draw_obj, bbox, style, fill_col):
            x0, y0, x1, y1 = bbox
            if style == "Circle" or style == "Circle (Dots)":
                draw_obj.ellipse(bbox, fill=fill_col)
            elif style == "Rounded" or style == "Rounded Box":
                # Rayon proportionnel à la taille
                radius = (x1 - x0) * 0.3
                draw_obj.rounded_rectangle(bbox, radius=radius, fill=fill_col)
            elif style == "Squircle":
                # Un carré très arrondi
                radius = (x1 - x0) * 0.45
                draw_obj.rounded_rectangle(bbox, radius=radius, fill=fill_col)
            elif style == "Vertical Bars":
                 # Dessine une barre un peu plus fine
                 w = x1 - x0
                 margin = w * 0.15
                 draw_obj.rectangle([x0 + margin, y0, x1 - margin, y1], fill=fill_col)
            elif style == "Horizontal Bars":
                 h = y1 - y0
                 margin = h * 0.15
                 draw_obj.rectangle([x0, y0 + margin, x1, y1 - margin], fill=fill_col)
            else: # Square
                # Pixel perfect square
                draw_obj.rectangle(bbox, fill=fill_col)

        # 4. Dessin des Yeux (Finder Patterns)
        # Ratio QR strict : 7 modules. Noir(7) -> Blanc(5) -> Noir(3)
        def draw_finder_pattern(r, c):
            x = (c + safe_border) * module_size
            y = (r + safe_border) * module_size
            full_size = 7 * module_size
            
            # Cadre extérieur (7x7)
            draw_shape(draw, [x, y, x + full_size, y + full_size], eye_style, eye_color)
            
            # Masque Blanc intérieur (5x5)
            # On dessine un 'trou' de la couleur du fond
            offset_w = 1 * module_size
            size_w = 5 * module_size
            draw_shape(draw, [x + offset_w, y + offset_w, x + offset_w + size_w, y + offset_w + size_w], eye_style, bg_color)
            
            # Pupille (3x3)
            offset_p = 2 * module_size
            size_p = 3 * module_size
            draw_shape(draw, [x + offset_p, y + offset_p, x + offset_p + size_p, y + offset_p + size_p], eye_style, eye_color)

        # Identification des zones des yeux (7x7 modules + 1 module de séparation autour)
        def is_in_finder_zone(r, c):
            # Top-Left
            if r < 8 and c < 8: return True
            # Top-Right
            if r < 8 and c >= qr_width - 8: return True
            # Bottom-Left
            if r >= qr_height - 8 and c < 8: return True
            return False

        # 5. Boucle Principale (Données)
        for r in range(qr_height):
            for c in range(qr_width):
                if matrix[r][c]: # Si module noir
                    # On ne dessine pas si c'est dans la zone des yeux ou sous le logo
                    if not is_in_finder_zone(r, c) and not is_masked_by_logo(c, r):
                        x = (c + safe_border) * module_size
                        y = (r + safe_border) * module_size
                        
                        # Ajustement de taille pour les styles "Dots" pour laisser de l'air
                        padding = 0
                        if dot_style == "Circle (Dots)":
                            padding = module_size * 0.08
                        elif dot_style == "Rounded Box":
                            padding = module_size * 0.05
                            
                        bbox = [x + padding, y + padding, x + module_size - padding, y + module_size - padding]
                        draw_shape(draw, bbox, dot_style, dot_color)

        # 6. Dessin des Yeux (Par dessus tout pour être net)
        draw_finder_pattern(0, 0)
        draw_finder_pattern(0, qr_width - 7)
        draw_finder_pattern(qr_height - 7, 0)

        # 7. Collage du Logo
        if logo_image is not None and forbidden_zone is not None:
            logo_tensor = logo_image[0]
            logo_np = (logo_tensor.cpu().numpy() * 255).astype(np.uint8)
            logo_pil = Image.fromarray(logo_np).convert("RGBA")
            
            # Redimensionnement haute qualité
            logo_pil.thumbnail((target_logo_size, target_logo_size), Image.Resampling.LANCZOS)
            
            # Centrage
            pos_x = (real_img_size - logo_pil.width) // 2
            pos_y = (real_img_size - logo_pil.height) // 2
            
            img.paste(logo_pil, (pos_x, pos_y), logo_pil)

        return (pil2tensor(img.convert("RGB")),)
