# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
from nodes.secret_orion_pixel_video_encoder.implementation import Image, SYSTEM, cv2, folder_paths, glob, np, os, struct


class OrionPixelVideoDecoder:
    """
    Décodeur Universel.
    - Entrée 'video_frames' (Prioritaire) : Connectez un node 'Load Video' ou 'Load Image Batch' ici.
    - Entrée 'folder_path' (Secondaire) : Chemin vers un dossier de PNGs.
    """


    def decode_stream(self, compression, video_frames=None, folder_path=""):
        if video_frames is not None:
            frames = ((frame.cpu().numpy()[..., :3] * 255.0).round().astype(np.uint8) for frame in video_frames)
        elif folder_path and os.path.isdir(folder_path):
            files = sorted(glob.glob(os.path.join(folder_path, "*.png")))
            if len(files) > 10000:
                raise ValueError("The sequence exceeds 10,000 frames.")
            frames = (np.asarray(Image.open(file).convert("RGB")) for file in files)
        elif folder_path:
            frames = (cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) for frame in folder_paths.video_frames(folder_path))
        else:
            raise ValueError("Import a video or connect an image sequence.")

        # 3. Reconstruction (Lecture Header PMV1)
        fragments = {}
        total_frames_expected = 0
        valid_count = 0

        bytes_received = 0
        for img_np in frames:
            flat = img_np.flatten().tobytes()
            if len(flat) < 16: continue
            
            try:
                magic, idx, total, size = struct.unpack('<4sIII', flat[:16])
                if magic == b'PMV1' and 0 <= idx < total <= 10_000:
                    total_frames_expected = max(total_frames_expected, total)
                    if 16 + size <= len(flat) and idx not in fragments:
                        payload = flat[16 : 16 + size]
                        fragments[idx] = payload
                        valid_count += 1
                        bytes_received += size
            except struct.error:
                continue
            if bytes_received > folder_paths.MAX_UPLOAD:
                raise ValueError("The extracted data exceeds 32 MB.")

        if valid_count == 0:
            return ("Error: 0 valid PMV1 frames found.",)

        # 4. Assemblage final
        full_data = bytearray()
        missing = []
        for i in range(total_frames_expected):
            if i in fragments:
                full_data.extend(fragments[i])
            else:
                missing.append(str(i))
                
        if missing:
            return (f"Error: Missing frames {','.join(missing)} (Found {valid_count}/{total_frames_expected})",)

        # 5. Décompression
        try:
            text = SYSTEM.decompress(full_data, compression)
        except Exception as e:
            text = f"Error Decompression: {e}"

        return (text,)
