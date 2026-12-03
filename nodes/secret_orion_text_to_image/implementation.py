# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
import torch
import numpy as np
import re
from PIL import Image, ImageDraw, ImageFont, ImageOps

try:
    import pytesseract
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False

class OrionTextToImage:
    """
    Générateur d'images de texte (V9).
    - Auto-Trim : Nettoie les espaces vides finaux.
    - Wrapping : Coupe les mots trop longs.
    """


    def generate_text_image(self, text, width, height, font_size, font_type, margin):
        # Nettoyage des lignes vides finales qui causent des faux positifs "Truncated"
        text = text.rstrip()
        
        img = Image.new('RGB', (width, height), color='white')
        draw = ImageDraw.Draw(img)
        
        # Sélection Police
        font = None
        if "Monospace" in font_type:
            monos = ["consola.ttf", "cour.ttf", "Courier New.ttf", "DejaVuSansMono.ttf", "lucon.ttf"]
            for f_name in monos:
                try: font = ImageFont.truetype(f_name, font_size); break
                except: continue
        else:
            sans = ["arial.ttf", "DejaVuSans.ttf", "seguiemj.ttf"]
            for f_name in sans:
                try: font = ImageFont.truetype(f_name, font_size); break
                except: continue
        if font is None: font = ImageFont.load_default()

        # Wrapping Logic
        max_line_width = width - (2 * margin)
        lines = []
        
        for paragraph in text.split('\n'):
            words = paragraph.split(' ')
            current_line = []
            for word in words:
                word_len = font.getlength(word)
                if word_len > max_line_width:
                    if current_line:
                        lines.append(' '.join(current_line))
                        current_line = []
                    sub_word = ""
                    for char in word:
                        if font.getlength(sub_word + char) <= max_line_width:
                            sub_word += char
                        else:
                            lines.append(sub_word)
                            sub_word = char
                    if sub_word: current_line = [sub_word]
                else:
                    test_line = ' '.join(current_line + [word])
                    if font.getlength(test_line) <= max_line_width:
                        current_line.append(word)
                    else:
                        lines.append(' '.join(current_line))
                        current_line = [word]
            if current_line: lines.append(' '.join(current_line))
        
        bbox = font.getbbox("Ay") 
        line_height = (bbox[3] - bbox[1]) + int(font_size * 0.5)
        
        y_text = margin
        lines_written = 0
        is_truncated = False
        
        for line in lines:
            if y_text + line_height > height - margin:
                is_truncated = True
                break
            draw.text((margin, y_text), line, font=font, fill="black")
            y_text += line_height
            lines_written += 1

        img_np = np.array(img).astype(np.float32) / 255.0
        
        # Log intelligent
        if is_truncated:
            status = f"⚠️ Truncated ({len(lines)-lines_written} missing lines).\nIncrease the height or reduce the font size."
        else:
            status = f"✅ Fits ({lines_written} lines)."
        
        return (torch.from_numpy(img_np).unsqueeze(0), status)
