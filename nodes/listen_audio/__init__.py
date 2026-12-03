from utility_fields import slot, utility


NODE = utility("Listen Audio", "Audio", lambda audio: audio, (slot("audio", "Audio", "audio"),),
               (("out", "Audio", "audio"),), category="Input and Output", editor="listen-audio",
               terminal=True, icon="♫", description="Play a connected audio result directly on the canvas.")
