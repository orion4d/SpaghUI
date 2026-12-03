# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
import os
import numpy as np
import media_files as folder_paths
from PIL import Image

class OrionSaveImageClean:
    """
    Sauvegarde une image en SUPPRIMANT toutes les métadonnées Orion4D (Workflow JSON).
    Permet de 'nettoyer' l'image pour la distribution ou la sécurité.
    """


    def save_images_clean(self, images, filename_prefix, sub_folder, file_format):
        # 1. Préparation du dossier
        output_dir = folder_paths.get_output_directory()
        
        # Sécurisation du chemin
        safe_sub = "".join(c for c in sub_folder if c.isalnum() or c in "._-/\\").strip()
        full_output_dir = os.path.join(output_dir, safe_sub)
        
        if not os.path.exists(full_output_dir):
            try:
                os.makedirs(full_output_dir, exist_ok=True)
            except Exception as e:
                print(f"⚠️ Could not create directory '{full_output_dir}': {e}")
                full_output_dir = output_dir

        # 2. Boucle sur le batch d'images
        for i, image in enumerate(images):
            # Conversion Tensor -> Numpy -> PIL
            i_255 = 255. * image.cpu().numpy()
            img = Image.fromarray(np.clip(i_255, 0, 255).astype(np.uint8))
            
            # Gestion du format et extension
            if "JPG" in file_format:
                ext = "jpg"
                img = img.convert("RGB") # JPG ne gère pas la transparence
            elif "WEBP" in file_format:
                ext = "webp"
            else:
                ext = "png"
            
            # Nommage Incrémental
            safe_prefix = "".join(c for c in filename_prefix if c.isalnum() or c in "._-").strip()
            counter = 1
            filename = f"{safe_prefix}_{counter:05d}.{ext}"
            file_path = os.path.join(full_output_dir, filename)
            
            while os.path.exists(file_path):
                counter += 1
                filename = f"{safe_prefix}_{counter:05d}.{ext}"
                file_path = os.path.join(full_output_dir, filename)

            # 3. SAUVEGARDE "KILL METADATA"
            # L'astuce est de ne PAS passer l'argument 'pnginfo' ou 'exif'
            try:
                if ext == "jpg":
                    img.save(file_path, quality=95, optimize=True)
                elif ext == "webp":
                    img.save(file_path, quality=90, lossless=False)
                else:
                    # PNG par défaut : compress_level=4, pas de metadata passée
                    img.save(file_path, compress_level=4)
                
                print(f"🧹 Image saved without metadata: {file_path}")
                
            except Exception as e:
                print(f"❌ Erreur sauvegarde image : {e}")
            
        return {}
