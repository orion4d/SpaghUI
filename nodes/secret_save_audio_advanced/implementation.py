# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
import os
import torch
import numpy as np
import media_files as folder_paths
import datetime
import time
from pydub import AudioSegment

class SaveAudioAdvanced:
    """
    SaveAudioAdvanced V5 (Sub-folder Support).
    - Moteur Pydub (WAV/FLAC/MP3).
    - Gestion native des sous-dossiers (ex: "Missions/Secret").
    - Horodatage et Compteur automatique.
    """
    
    def __init__(self):
        self.output_dir = folder_paths.get_output_directory()
        self.type = "output"



    def save_audio_v5(self, audio, filename_prefix, sub_folder, format, add_timestamp, mp3_bitrate="320k"):
        
        # 1. Préparation Audio (Pydub Engine)
        audio_dict = audio
        source_waveform = audio_dict["waveform"]
        sample_rate = audio_dict["sample_rate"]
        
        if isinstance(source_waveform, torch.Tensor):
            if source_waveform.ndim == 3:
                waveform = source_waveform[0].cpu().numpy()
            else:
                waveform = source_waveform.cpu().numpy()
        else:
            waveform = source_waveform

        if waveform.shape[0] < waveform.shape[1]:
            waveform = waveform.T
            
        audio_int16 = (waveform * 32767).astype(np.int16)
        
        try:
            channels = audio_int16.shape[1] if audio_int16.ndim > 1 else 1
            segment = AudioSegment(
                data=audio_int16.tobytes(), 
                sample_width=2, 
                frame_rate=sample_rate, 
                channels=channels
            )
        except Exception as e:
            print(f"❌ Erreur AudioSegment: {e}")
            return {"ui": {"text": [f"Error: {e}"]}}

        # 2. Construction du Chemin (Path Logic)
        
        # A. Gestion du Timestamp sur le nom de fichier
        current_filename = filename_prefix
        if add_timestamp == "Date_Time":
            timestamp = datetime.datetime.now().strftime("_%Y-%m-%d_%H-%M-%S")
            current_filename += timestamp
        elif add_timestamp == "Unix_Epoch":
            current_filename += f"_{int(time.time())}"

        # B. Fusion Sous-dossier + Nom de fichier
        # Orion4D comprend que "Dossier/Fichier" signifie créer le dossier
        full_output_definition = current_filename
        if sub_folder and sub_folder.strip():
            # On nettoie les slashs pour être sûr
            clean_folder = sub_folder.strip().replace("\\", "/")
            full_output_definition = f"{clean_folder}/{current_filename}"

        # C. Calcul du chemin final par Orion4D (crée les dossiers si besoin)
        # get_save_image_path gère automatiquement le compteur (0001, 0002...)
        resolved_full_output_folder, resolved_base_filename, counter, resolved_subfolder, _ = \
            folder_paths.get_save_image_path(full_output_definition, self.output_dir, 0, 0)
            
        # Déterminer l'extension
        extension = "wav"
        if "FLAC" in format: extension = "flac"
        if "MP3" in format: extension = "mp3"

        final_filename = f"{resolved_base_filename}_{counter:05}.{extension}"
        full_output_path = os.path.join(resolved_full_output_folder, final_filename)

        # 3. Sauvegarde
        try:
            if "WAV" in format:
                segment.export(full_output_path, format="wav")
            elif "FLAC" in format:
                segment.export(full_output_path, format="flac")
            elif "MP3" in format:
                segment.export(full_output_path, format="mp3", bitrate=mp3_bitrate)
                
            print(f"✅ Audio saved to: {full_output_path}")

        except Exception as e:
            print(f"❌ Erreur sauvegarde disque : {e}")
            return {"ui": {"text": [f"Save Error: {e}"]}}

        # 4. Retour UI
        return {
            "ui": {
                "audio": [{
                    "filename": final_filename,
                    "subfolder": resolved_subfolder,
                    "type": "output"
                }]
            }
        }
