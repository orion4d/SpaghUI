# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
from nodes.secret_text_to_morse.implementation import np, torch


class MorseToAudio:

    def generate_audio(self, morse_code, frequency, wpm, sample_rate, volume):
        dot_duration = 1.2 / wpm
        t_dot = dot_duration
        t_dash = dot_duration * 3
        t_gap_symbol = dot_duration * 1
        t_gap_letter = dot_duration * 3
        t_gap_word = dot_duration * 7
        
        def make_tone(duration):
            num_samples = int(duration * sample_rate)
            t = np.linspace(0, duration, num_samples, endpoint=False)
            waveform = np.sin(2 * np.pi * frequency * t)
            fade_len = min(100, num_samples // 2)
            if fade_len > 0:
                waveform[:fade_len] *= np.linspace(0, 1, fade_len)
                waveform[-fade_len:] *= np.linspace(1, 0, fade_len)
            return waveform * volume

        def make_silence(duration):
            num_samples = int(duration * sample_rate)
            return np.zeros(num_samples)

        audio_parts = []
        morse_code = morse_code.strip()
        last_was_symbol = False
        
        i = 0
        while i < len(morse_code):
            char = morse_code[i]
            if char == '.':
                if last_was_symbol: audio_parts.append(make_silence(t_gap_symbol))
                audio_parts.append(make_tone(t_dot))
                last_was_symbol = True
            elif char == '-' or char == '_':
                if last_was_symbol: audio_parts.append(make_silence(t_gap_symbol))
                audio_parts.append(make_tone(t_dash))
                last_was_symbol = True
            elif char == ' ':
                audio_parts.append(make_silence(t_gap_letter))
                last_was_symbol = False
            elif char == '/':
                audio_parts.append(make_silence(t_gap_word))
                last_was_symbol = False
            i += 1
            
        if not audio_parts: full_audio = np.zeros(sample_rate)
        else: full_audio = np.concatenate(audio_parts)
            
        tensor_audio = torch.from_numpy(full_audio).float().unsqueeze(0).unsqueeze(0) 
        return ({"waveform": tensor_audio, "sample_rate": sample_rate},)
