from media_nodes import define
from sound_values import MAX_AUDIO_TEXT


NODE = define(__file__, native_audio=True, text_limits={"base64_string": MAX_AUDIO_TEXT})
