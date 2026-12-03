# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
import torch
import numpy as np
import os
import media_files as folder_paths
import io
import glob

try:
    import cv2
    OPENCV_AVAILABLE = True
except ImportError:
    OPENCV_AVAILABLE = False

try:
    import segno
    SEGNO_AVAILABLE = True
except ImportError: pass

try:
    import zxingcpp
    ZXING_AVAILABLE = True
except ImportError: pass

from PIL import Image

class OrionVideoQRGenerator:
    """
    Générateur de Flux QR (V2).
    - Format Carré paramétrable (512 -> 4096 px).
    - Sortie : Vidéo AVI ou Séquence d'images PNG.
    - Gestion des dossiers et sous-dossiers.
    - Contrôle de densité pour survivre à la compression (YouTube).
    """
    


    def generate_sequence(self, text, filename_prefix, sub_folder, export_mode, size_px, fps, chunk_size, error_correction):
        if not SEGNO_AVAILABLE: return ("Erreur: Segno manquant",)

        # 1. Gestion des Dossiers
        # Orion4D Output -> sub_folder
        output_dir = folder_paths.get_output_directory()
        final_dir = os.path.join(output_dir, sub_folder)
        
        if not os.path.exists(final_dir):
            try:
                os.makedirs(final_dir)
            except Exception as e:
                return (f"Could not create directory: {e}",)

        # 2. Découpage (Chunking) & Protocole
        # Header: "O4D|Index|Total|Data"
        total_len = len(text)
        chunks = [text[i:i+chunk_size] for i in range(0, total_len, chunk_size)]
        total_chunks = len(chunks)
        
        print(f"🎬 Orion4D: Generating {total_chunks} frames (mode: {export_mode}, size: {size_px}px)...")
        print(f"ℹ️ Density: {chunk_size} characters per QR. Error correction: {error_correction}.")

        ec_map = {"L (7%)": "L", "M (15%)": "M", "Q (25%)": "Q", "H (30%)": "H"}
        ec = ec_map[error_correction]

        # Initialisation Vidéo si besoin
        video_writer = None
        avi_path = os.path.join(final_dir, f"{filename_prefix}.avi")
        
        if export_mode == "Video File (.avi)":
            if not OPENCV_AVAILABLE: return ("OpenCV is required for video export.",)
            fourcc = cv2.VideoWriter_fourcc(*'MJPG')
            video_writer = cv2.VideoWriter(avi_path, fourcc, float(fps), (size_px, size_px))

        # 3. Boucle de Génération
        for i, chunk_data in enumerate(chunks):
            # Payload
            payload = f"O4D|{i}|{total_chunks}|{chunk_data}"
            
            # Génération QR (Segno)
            # Micro-optimisation : Pour YouTube, on force une version minimale si possible ? 
            # Non, on laisse Segno gérer, mais on utilise le chunk_size pour limiter la complexité.
            qr = segno.make(payload, error=ec)
            
            # Rendu PIL
            buffer = io.BytesIO()
            # On génère un peu plus petit et on resize proprement pour avoir des bords nets (anti-aliasing OFF)
            qr.save(buffer, kind='png', scale=10, border=2, dark="black", light="white")
            buffer.seek(0)
            pil_img = Image.open(buffer).convert("RGB")
            
            # Resize Carré Exact (Nearest Neighbor pour garder les pixels nets)
            pil_resized = pil_img.resize((size_px, size_px), Image.Resampling.NEAREST)
            
            # EXPORT
            if export_mode == "Image Sequence (.png)":
                # Nom: prefix_00001.png
                frame_name = f"{filename_prefix}_{i:05d}.png"
                frame_path = os.path.join(final_dir, frame_name)
                pil_resized.save(frame_path)
                
            elif export_mode == "Video File (.avi)":
                # Convert PIL -> OpenCV BGR
                frame_np = np.array(pil_resized)
                frame_bgr = cv2.cvtColor(frame_np, cv2.COLOR_RGB2BGR)
                video_writer.write(frame_bgr)

        # Finalisation
        result_path = final_dir # Par défaut on retourne le dossier
        
        if export_mode == "Video File (.avi)":
            # Quelques frames noires à la fin
            black = np.zeros((size_px, size_px, 3), dtype=np.uint8)
            for _ in range(fps): video_writer.write(black)
            video_writer.release()
            result_path = avi_path
            print(f"✅ AVI saved: {avi_path}")
        else:
            print(f"✅ PNG sequence saved to: {final_dir}")

        return (result_path,)
