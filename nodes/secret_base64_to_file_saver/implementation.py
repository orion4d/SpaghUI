# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
import os
import base64
import media_files as folder_paths


class Base64ToFileSaver:
    """
    Reçoit une chaîne Base64 et la sauvegarde en tant que fichier original
    dans le dossier 'output' de Orion4D.
    """
    

    def save_file(self, base64_string, filename_prefix, extension):
        output_dir = folder_paths.get_output_directory()
        
        # Nettoyage de la chaîne (au cas où il y aurait des headers data:...)
        if "," in base64_string[:100]:
            base64_string = base64_string.split(",", 1)[1]
            
        try:
            file_bytes = base64.b64decode(base64_string)
        except Exception as e:
            print(f"❌ Base64 Decode Error: {e}")
            return ("Error",)

        # Génération nom unique
        filename = f"{filename_prefix}.{extension}"
        counter = 1
        while os.path.exists(os.path.join(output_dir, filename)):
            filename = f"{filename_prefix}_{counter}.{extension}"
            counter += 1
            
        output_path = os.path.join(output_dir, filename)
        
        with open(output_path, "wb") as f:
            f.write(file_bytes)
            
        print(f"💾 File Saved: {output_path} ({len(file_bytes)} bytes)")
        return (output_path,)
