# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
import io

from media_files import decode_base64
from sound_values import MAX_AUDIO_WAV_BYTES, load_audio


class Base64ToAudio:
    """Decode a WAV or another supported audio format, including data URIs."""

    def decode_audio(self, base64_string):
        if not base64_string or len(base64_string) < 10:
            raise ValueError("The Base64 string is empty or too short.")
        try:
            raw = decode_base64(base64_string, limit=MAX_AUDIO_WAV_BYTES)
            return (load_audio(io.BytesIO(raw)),)
        except (ValueError, OSError) as exc:
            raise ValueError(f"The Base64 data does not contain valid audio. {exc}") from exc
