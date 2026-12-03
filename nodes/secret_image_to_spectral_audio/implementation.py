# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
import torch
import numpy as np
from PIL import Image
import scipy.signal

class ImageToSpectralAudio:
    """
    V2: Transforme une image en audio.
    L'image est étirée pour remplir tout le spectre fréquentiel (pour maximiser la qualité).
    La taille originale est perdue ici, il faudra la redonner au décodeur.
    """


    def convert_img_to_audio(self, image, duration_seconds, sample_rate, min_freq, max_freq):
        # 1. Préparation
        img_tensor = image[0]
        img_np = (img_tensor.cpu().numpy() * 255).astype(np.uint8)
        pil_img = Image.fromarray(img_np).convert("L")
        
        # Configuration FFT (Haute résolution)
        n_fft = 2048
        hop_length = int(n_fft / 4)
        
        # Calcul dimensions cibles
        num_frames = int((duration_seconds * sample_rate) / hop_length)
        target_height = (n_fft // 2) + 1 # Généralement 1025 px
        
        # On redimensionne l'image pour coller à la grille Audio
        pil_resized = pil_img.resize((num_frames, target_height), Image.Resampling.BILINEAR)
        
        # Inversion Y (Graves en bas)
        pil_resized = pil_resized.transpose(Image.FLIP_TOP_BOTTOM)
        
        # Conversion Magnitude
        spectrogram = np.array(pil_resized).astype(np.float32)
        spectrogram = spectrogram / 255.0
        spectrogram = np.power(spectrogram, 2) * 50.0 # Contraste

        # 2. Phase Aléatoire (Reconstruction)
        phase = 2 * np.pi * np.random.random_sample(spectrogram.shape)
        complex_spec = spectrogram * np.exp(1j * phase)
        
        # 3. Génération Audio (ISTFT)
        _, audio_data = scipy.signal.istft(complex_spec, fs=sample_rate, nperseg=n_fft, noverlap=n_fft-hop_length)
        
        # Normalisation
        max_val = np.max(np.abs(audio_data))
        if max_val > 0: audio_data = audio_data / max_val
            
        audio_tensor = torch.from_numpy(audio_data.astype(np.float32)).unsqueeze(0).unsqueeze(0)
        
        return ({"waveform": audio_tensor, "sample_rate": sample_rate},)
