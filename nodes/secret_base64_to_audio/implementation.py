# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
from nodes.secret_audio_to_base64.implementation import decode_base64, io, load_audio, torch


class Base64ToAudio:
    """
    Décode une chaîne Base64 en Audio.
    Robuste aux en-têtes Data URI (data:audio/wav;base64,...).
    """


    def decode_audio(self, base64_string):
        try:
            if not base64_string or len(base64_string) < 10:
                raise ValueError("The Base64 string is empty or too short.")

            # Nettoyage bourrin des headers HTML/DataURI (ex: data:audio/wav;base64,...)
            if "," in base64_string[:100]: # On regarde juste le début
                base64_string = base64_string.split(",", 1)[1]
            
            # Nettoyage des espaces/retours à la ligne
            base64_string = base64_string.translate(str.maketrans('', '', ' \n\t\r'))

            # 1. Décodage Base64 -> Bytes
            audio_bytes = decode_base64(base64_string)
            buffer = io.BytesIO(audio_bytes)
            
            # 2. Lecture via Soundfile (Beaucoup plus robuste que torchaudio.load sur buffer)
            # data est [Samples, Channels]
            decoded = load_audio(buffer)
            data, sample_rate = decoded.samples.T, decoded.rate
            
            # 3. Conversion Numpy -> Tensor
            tensor = torch.from_numpy(data).float()
            
            # Gestion mono/stéréo au format [lot, canaux, échantillons].
            if tensor.ndim == 1:
                # Mono [Samples] -> [1, 1, Samples]
                tensor = tensor.unsqueeze(0).unsqueeze(0)
            else:
                # Stereo [Samples, Channels] -> [Channels, Samples] -> [1, Channels, Samples]
                tensor = tensor.permute(1, 0).unsqueeze(0)
            
            return ({"waveform": tensor, "sample_rate": sample_rate},)
            
        except Exception as e:
            print(f"❌ Erreur Base64ToAudio : {e}")
            raise ValueError(f"The Base64 data does not contain valid audio. {e}") from e
