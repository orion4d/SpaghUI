# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
from nodes.secret_orion_video_qr_generator.implementation import Image, OPENCV_AVAILABLE, ZXING_AVAILABLE, cv2, folder_paths, glob, os, zxingcpp


class OrionVideoQRReader:
    """
    Lecteur Hybride (V2).
    Accepte soit un fichier VIDÉO (.avi, .mp4), soit un DOSSIER contenant des images PNG.
    """
    


    def read_source(self, input_path):
        if not ZXING_AVAILABLE: return ("", "Erreur: Zxing manquant")

        # Résolution du chemin (Input ou Output)
        valid_path = input_path
        if not os.path.exists(valid_path):
            p1 = os.path.join(folder_paths.get_output_directory(), input_path)
            p2 = os.path.join(folder_paths.get_input_directory(), input_path)
            if os.path.exists(p1): valid_path = p1
            elif os.path.exists(p2): valid_path = p2
            else: return ("", f"Path not found: {input_path}")

        fragments = {}
        total_frames_expected = 0
        frames_processed = 0
        
        # MODE DOSSIER (Séquence Images)
        if os.path.isdir(valid_path):
            print(f"📂 Orion Reader: Scanning directory {valid_path}...")
            # On cherche les PNG, JPG, JPEG
            files = sorted(glob.glob(os.path.join(valid_path, "*.*")))
            image_files = [f for f in files if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
            if len(image_files) > 10_000:
                raise ValueError("The sequence exceeds 10,000 frames.")
            
            for img_path in image_files:
                frames_processed += 1
                try:
                    # Lecture directe PIL
                    pil_img = Image.open(img_path).convert("L")
                    self._scan_image(pil_img, fragments)
                except Exception as e:
                    print(f"Erreur lecture image {img_path}: {e}")
                    
            if fragments:
                 # On devine le total basé sur le max index trouvé si non défini
                 # (Le protocole envoie le total à chaque frame, donc _scan_image le met à jour)
                 pass

        # MODE FICHIER (Vidéo)
        else:
            if not OPENCV_AVAILABLE: return ("", "OpenCV is required to read video.")
            print(f"🎞️ Orion Reader: Scanning video {valid_path}...")
            for frame in folder_paths.video_frames(valid_path):
                frames_processed += 1
                
                # BGR -> Gray -> PIL
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                pil_img = Image.fromarray(gray)
                self._scan_image(pil_img, fragments)

        # RECONSTRUCTION
        if not fragments:
            return ("", f"No fragments found in {frames_processed} sources.")

        # On récupère le Total attendu depuis n'importe quel fragment valide
        # (format: O4D|idx|TOTAL|data)
        # On prend le max des 'total' rapportés par les fragments
        detected_totals = [v['total'] for v in fragments.values()]
        if not detected_totals: return ("", "Erreur header")
        total_frames_expected = max(detected_totals)

        final_text = ""
        missing = []
        
        for i in range(total_frames_expected):
            if i in fragments:
                final_text += fragments[i]['data']
            else:
                missing.append(str(i))
                final_text += "[MISSING]"

        status = f"Source: {'Directory' if os.path.isdir(valid_path) else 'Video'}\n"
        status += f"Frames scanned: {frames_processed}\n"
        status += f"Fragments uniques: {len(fragments)} / {total_frames_expected}\n"
        if missing: status += f"⚠️ MANQUANTS: {', '.join(missing)}"
        else: status += "✅ SUCCESS."

        return (final_text, status)

    def _scan_image(self, pil_img, fragments_dict):
        """Helper pour scanner une image et mettre à jour le dico"""
        results = zxingcpp.read_barcodes(pil_img)
        if results:
            text = results[0].text
            if text.startswith("O4D|"):
                try:
                    parts = text.split("|", 3)
                    idx = int(parts[1])
                    tot = int(parts[2])
                    data = parts[3]
                    
                    if 0 <= idx < tot <= 10_000 and idx not in fragments_dict:
                        fragments_dict[idx] = {'total': tot, 'data': data}
                except: pass
