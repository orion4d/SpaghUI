# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
import os
import json
import numpy as np
import media_files as folder_paths
from PIL import Image, PngImagePlugin
from datetime import datetime

class OrionWorkflowInjector:
    """
    Injecte un JSON de workflow Orion4D spécifique dans une image.
    L'image résultante, une fois glissée dans Orion4D, chargera ce workflow injecté
    (et NON le workflow qui a servi à créer l'image).
    """


    def inject_and_save(self, image, json_workflow, filename_prefix, sub_folder, add_timestamp):
        if len(json_workflow) > 512 * 1024:
            raise ValueError("The workflow exceeds 512 KB.")
        workflow = json.loads(json_workflow)
        if (not isinstance(workflow, dict) or workflow.get("version") != 1
                or not isinstance(workflow.get("nodes"), list) or len(workflow["nodes"]) > 100):
            raise ValueError("The text must contain a version 1 Orion4D workflow.")

        # 2. Préparation du dossier
        output_dir = folder_paths.get_output_directory()
        safe_sub = "".join(c for c in sub_folder if c.isalnum() or c in "._-/\\").strip()
        full_output_dir = os.path.join(output_dir, safe_sub)
        
        if not os.path.exists(full_output_dir):
            os.makedirs(full_output_dir, exist_ok=True)

        # 3. Préparation Metadonnées (Le Payload)
        metadata = PngImagePlugin.PngInfo()
        # Orion4D cherche la clé 'workflow' pour charger le graphe.
        metadata.add_text("workflow", json_workflow)
        # On peut ajouter 'prompt' si on a l'API format, mais 'workflow' suffit pour l'interface graphique.

        # 4. Sauvegarde
        results = []
        
        # Gestion Batch
        for i, img_tensor in enumerate(image):
            # Tensor -> PIL
            i_255 = 255. * img_tensor.cpu().numpy()
            img = Image.fromarray(np.clip(i_255, 0, 255).astype(np.uint8))
            
            # Nommage
            timestamp_str = ""
            if add_timestamp == "Enabled":
                timestamp_str = f"_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            
            safe_prefix = "".join(c for c in filename_prefix if c.isalnum() or c in "._-").strip()
            
            # Gestion compteur pour ne pas écraser
            counter = 1
            filename = f"{safe_prefix}{timestamp_str}_{counter:05d}.png"
            file_path = os.path.join(full_output_dir, filename)
            
            while os.path.exists(file_path):
                counter += 1
                filename = f"{safe_prefix}{timestamp_str}_{counter:05d}.png"
                file_path = os.path.join(full_output_dir, filename)

            # Écriture avec métadonnées forcées
            img.save(file_path, pnginfo=metadata, compress_level=4)
            print(f"💉 Workflow embedded in: {file_path}")
            results.append(file_path)

        return (results[0],)
