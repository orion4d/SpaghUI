# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
import os
import json
import media_files as folder_paths
import time

class OrionWorkflowSaver:
    """
    Transforme une chaîne de texte (issue d'un QR code par exemple)
    en un fichier .json valide pour Orion4D.
    """


    def save_workflow(self, json_text, filename_prefix, active):
        if not active:
            return ("Disabled",)

        # 1. Validation du JSON
        try:
            workflow_data = json.loads(json_text)
        except json.JSONDecodeError as e:
            print(f"❌ [Orion Agent] The input text is not valid JSON.\n{e}")
            return ("Error: Invalid JSON",)

        if (not isinstance(workflow_data, dict) or workflow_data.get("version") != 1
                or not isinstance(workflow_data.get("nodes"), list) or len(workflow_data["nodes"]) > 100):
            raise ValueError("The text must contain a version 1 Orion4D workflow.")

        # 3. Préparation du chemin de sauvegarde
        output_dir = folder_paths.get_output_directory()
        
        # Ajout d'un timestamp pour éviter d'écraser les missions précédentes
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        safe_name = "".join(c for c in filename_prefix if c.isalnum() or c in "._-").strip()
        filename = f"{safe_name}_{timestamp}.json"
        
        filepath = os.path.join(output_dir, filename)

        # 4. Écriture du fichier
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                # indent=2 permet de rendre le fichier lisible par un humain
                json.dump(workflow_data, f, indent=2, ensure_ascii=False)
            
            print(f"🕵️ [Orion Agent] Workflow decoded and saved: {filepath}")
            print("👉 Drag this file from the output directory onto the canvas to open it.")
            
        except Exception as e:
            print(f"❌ Erreur sauvegarde : {e}")
            return (f"Error: {e}",)

        return (filepath,)

# Mappings
