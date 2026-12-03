# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
from nodes.secret_image_to_spectral_audio.implementation import Image, np, scipy, torch


class SpectralAudioToImage:
    """
    V2: Visualiseur avec RESTAURATION DE RATIO.
    Permet de redimensionner l'image de sortie pour retrouver le format original.
    """


    def convert_audio_to_img(self, audio, contrast, brightness, target_width, target_height):
        waveform = audio['waveform']
        sample_rate = audio['sample_rate']
        
        if waveform.dim() == 3: waveform = waveform[0]
        if waveform.shape[0] > 1: waveform = torch.mean(waveform, dim=0)
        else: waveform = waveform.squeeze(0)
            
        audio_np = waveform.cpu().numpy()
        
        # 1. Analyse Spectrale
        f, t, Zxx = scipy.signal.stft(audio_np, fs=sample_rate, nperseg=2048)
        magnitude = np.abs(Zxx)
        magnitude = 20 * np.log10(magnitude + 1e-6)
        
        # 2. Normalisation Image
        min_val = np.min(magnitude)
        max_val = np.max(magnitude)
        if max_val - min_val > 0:
            img_data = ((magnitude - min_val) / (max_val - min_val)) * 255.0
        else:
            img_data = magnitude
            
        img_data = (img_data * contrast) + brightness
        img_data = np.clip(img_data, 0, 255).astype(np.uint8)
        
        # 3. Création PIL & Inversion
        pil_img = Image.fromarray(img_data).convert("RGB")
        pil_img = pil_img.transpose(Image.FLIP_TOP_BOTTOM)
        
        # 4. REDIMENSIONNEMENT INTELLIGENT
        # Si l'utilisateur a demandé une taille spécifique (ex: 1024x640)
        if target_width > 0 and target_height > 0:
            pil_img = pil_img.resize((target_width, target_height), Image.Resampling.LANCZOS)
        
        img_tensor = torch.from_numpy(np.array(pil_img).astype(np.float32) / 255.0).unsqueeze(0)
        
        return (img_tensor,)
