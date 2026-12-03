# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
from nodes.secret_text_to_morse.implementation import np
from nodes.secret_morse_to_text.implementation import MorseToText


class AudioToMorse:

    def analyze_audio(self, audio, threshold, smooth_window, manual_wpm=0):
        waveform = audio['waveform']
        sample_rate = audio['sample_rate']
        
        if waveform.dim() == 3: sig = waveform[0, 0, :].cpu().numpy()
        else: sig = waveform.cpu().numpy()

        # Enveloppe & Seuillage
        abs_sig = np.abs(sig)
        kernel = np.ones(smooth_window) / smooth_window
        envelope = np.convolve(abs_sig, kernel, mode='same')
        
        if np.max(envelope) > 0: envelope /= np.max(envelope)
        binary_sig = envelope > threshold
        
        changes = np.diff(binary_sig.astype(int))
        change_indices = np.where(changes != 0)[0]
        
        if len(change_indices) == 0: return ("", "")

        durations = np.diff(change_indices)
        current_state = binary_sig[change_indices[0]] 
        
        sequence = [] 
        on_durations = []
        for dur in durations:
            # Filtre de bruit minimum (5ms)
            if dur > sample_rate * 0.005: 
                current_state = not current_state
                sequence.append((current_state, dur))
                if current_state: on_durations.append(dur)

        if not on_durations: return ("Signal faible", "")

        # --- LOGIQUE DE CALIBRATION ---
        if manual_wpm > 0:
            # Mode Manuel : On calcule mathématiquement la durée d'un point
            # Dot duration = 1.2 / WPM
            dot_ref = (1.2 / manual_wpm) * sample_rate
        else:
            # Mode Auto : On devine via les centiles (Peut échouer sur des nombres)
            on_durations.sort()
            dot_ref = np.percentile(on_durations, 33)

        # Seuils
        dash_threshold = dot_ref * 2.0
        word_gap_threshold = dot_ref * 5.0
        letter_gap_threshold = dot_ref * 2.0
        
        morse_str = ""
        for is_on, dur in sequence:
            if is_on:
                if dur > dash_threshold: morse_str += "-"
                else: morse_str += "."
            else:
                if dur > word_gap_threshold: morse_str += " / "
                elif dur > letter_gap_threshold: morse_str += " "
        
        # Décodage Texte pour preview
        try:
            decoder = MorseToText()
            decoded_text = decoder.decode(morse_str, False)[0]
        except:
            decoded_text = "???"

        return (decoded_text, morse_str)
