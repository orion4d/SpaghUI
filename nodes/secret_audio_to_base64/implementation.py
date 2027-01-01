# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
import base64


class AudioToBase64:
    """Encode the graph's PCM16 WAV without duplicating the float32 samples."""

    def encode_audio(self, audio):
        return (base64.b64encode(audio.wav()).decode("ascii"),)
