# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
import os
import media_files as folder_paths
import torch
import numpy as np
import tempfile
from PIL import Image
from datetime import datetime

# Import conditionnel fpdf2
try:
    from fpdf import FPDF
    FPDF_AVAILABLE = True
except ImportError:
    FPDF_AVAILABLE = False

class OrionSimplePDF:
    """
    Générateur de Rapport PDF 'Sérieux'.
    - Format A4 Multi-pages.
    - 4 Images (Max 15cm large).
    - 10 Champs Texte (Titre + Contenu).
    - Style sobre et professionnel.
    """
    


    def generate_simple_pdf(self, filename, report_title, **kwargs):
        if not FPDF_AVAILABLE:
            print("❌ Erreur: 'fpdf2' manquant. (pip install fpdf2)")
            return ("",)

        # --- CONFIGURATION PDF (A4) ---
        pdf = FPDF(orientation='P', unit='mm', format='A4')
        pdf.set_auto_page_break(auto=True, margin=20)
        pdf.add_page()
        
        # Marges (A4 = 210mm large. Marge gauche/droite = 20mm -> Reste 170mm)
        # Images max 150mm (15cm)
        
        # --- 1. TITRE PRINCIPAL ---
        pdf.set_font("Helvetica", "B", 18)
        pdf.cell(0, 10, report_title, ln=True, align='C')
        pdf.ln(10) # Espace après titre

        # --- 2. TRAITEMENT DES IMAGES (1 à 4) ---
        def add_image_to_pdf(image_key):
            img_tensor = kwargs.get(image_key)
            if img_tensor is None: return

            # Conversion du tableau image vers Pillow.
            i_np = (img_tensor[0].cpu().numpy() * 255).astype(np.uint8)
            pil_img = Image.fromarray(i_np)

            # Sauvegarde temporaire
            with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
                pil_img.save(tmp.name)
                tmp_path = tmp.name

            try:
                # Calcul dimensions pour centrage (Max 150mm)
                # FPDF gère le ratio automatiquement si on donne juste W
                target_w = 150 
                
                # Centrage : A4=210. (210 - 150) / 2 = 30mm de marge gauche
                x_pos = (210 - target_w) / 2
                
                pdf.image(tmp_path, x=x_pos, w=target_w)
                pdf.ln(5) # Petit espace entre les images
            except Exception as e:
                print(f"Erreur Image PDF: {e}")
            finally:
                if os.path.exists(tmp_path): os.remove(tmp_path)

        # Boucle sur les 4 images possibles
        for i in range(1, 5):
            add_image_to_pdf(f"image_{i}")

        pdf.ln(10) # Espace après les images

        # --- 3. TRAITEMENT DES TEXTES (1 à 10) ---
        # On remet la police standard pour le texte
        
        for i in range(1, 11):
            label = kwargs.get(f"label_{i}")
            text = kwargs.get(f"text_{i}")
            
            # On n'affiche que si le texte contient quelque chose
            if text and text.strip():
                # TITRE DE SECTION (Label)
                pdf.set_font("Helvetica", "B", 12)
                # Couleur gris foncé pour le label
                pdf.set_text_color(50, 50, 50) 
                pdf.cell(0, 8, label.upper(), ln=True)
                
                # CONTENU (Text)
                pdf.set_font("Helvetica", "", 10)
                pdf.set_text_color(0, 0, 0)
                
                # Nettoyage caractères spéciaux basiques
                safe_text = str(text).replace("’", "'").replace("€", "EUR")
                
                # Multi_cell pour le retour à la ligne
                pdf.multi_cell(0, 5, safe_text)
                
                pdf.ln(5) # Espace entre les blocs

        # --- 4. FOOTER (Numérotation simple) ---
        # FPDF standard ne met pas de footer auto sans class extend, 
        # on ajoute juste un timestamp à la fin du doc.
        pdf.ln(10)
        pdf.set_font("Helvetica", "I", 8)
        pdf.set_text_color(128, 128, 128)
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        pdf.cell(0, 5, f"Generated with Orion4D - {ts}", align='R')

        # --- SAUVEGARDE ---
        output_dir = folder_paths.get_output_directory()
        pdf_dir = os.path.join(output_dir, "Rapports_Orion")
        if not os.path.exists(pdf_dir):
            os.makedirs(pdf_dir)
            
        full_path = os.path.join(pdf_dir, f"{filename}.pdf")
        
        try:
            pdf.output(full_path)
            print(f"✅ PDF saved: {full_path}")
            return (full_path,)
        except Exception as e:
            print(f"❌ Erreur sauvegarde PDF : {e}")
            return ("",)
