"""Audio graph and Base64 regression checks without large fixtures or FFmpeg."""
import base64
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import spaghui_app
import media_files
import sound_values as sound
from nodes.secret_audio_to_base64 import NODE as encode
from nodes.secret_base64_to_audio import NODE as decode
from nodes.secret_save_text_file import NODE as save


class AudioExportTests(unittest.TestCase):
    def test_long_stereo_budget_and_connected_text_fields(self):
        frames = 21_794_176
        sound.check_sample_budget(frames, 48000, 2)
        sound.check_sample_budget(sound.MAX_SAMPLES // 2, 48000, 2)
        with self.assertRaisesRegex(ValueError, "48000 Hz.*2 channel"):
            sound.check_sample_budget(sound.MAX_SAMPLES // 2 + 1, 48000, 2)
        wav_size = sound.MAX_SAMPLES * 2 + 44
        self.assertGreaterEqual(sound.MAX_AUDIO_WAV_BYTES, wav_size)
        for node, field in ((decode, "base64_string"), (save, "text")):
            self.assertGreaterEqual(node.fields[field]["maximumLength"], 4 * ((wav_size + 2) // 3))
        self.assertEqual(save.fields["filename"]["maximumLength"], 44 * 1024 * 1024)
        self.assertEqual(media_files.MAX_UPLOAD, 32 * 1024 * 1024)

    def test_exact_limit_and_oversized_input(self):
        samples = np.zeros((2, 5), dtype=np.float32)
        wav = sound.Audio(samples, 48000).wav()
        with patch.object(sound, "MAX_SAMPLES", 10):
            self.assertEqual(sound.load_audio(io.BytesIO(wav)).samples.shape, (2, 5))
        with patch.object(sound, "MAX_SAMPLES", 9):
            with self.assertRaisesRegex(ValueError, "exceeds"):
                sound.load_audio(io.BytesIO(wav))
            with self.assertRaisesRegex(ValueError, "exceeds"):
                sound.Audio(samples, 48000)

    def test_base64_wav_export_and_roundtrip(self):
        samples = np.zeros((2, 210_000), dtype=np.float32)
        samples[0, 0], samples[1, -1] = 0.5, -0.75
        source = sound.Audio(samples, 48000)
        with tempfile.TemporaryDirectory() as directory, media_files.exports(Path(directory)):
            text = encode.process({}, source)["out"]
            self.assertGreater(len(text), 1024 * 1024)
            self.assertEqual(base64.b64decode(text, validate=True), source.wav())
            save.process({}, text, None, None, None)
            exported = next(Path(directory).rglob("*.txt")).read_bytes()
            self.assertEqual(exported, text.encode("ascii"))
            uri = "data:audio/wav;base64," + text[:76] + "\r\n" + text[76:]
            restored = decode.process({}, uri)["out"]
            self.assertEqual(restored.rate, 48000)
            np.testing.assert_array_equal(restored.samples, samples)

    def test_invalid_audio_and_nonfinite_tail(self):
        with self.assertRaisesRegex(ValueError, "Base64"):
            decode.process({}, "invalid-Base64!!")
        values = np.zeros((1, 65537), dtype=np.float32)
        values[0, -1] = np.nan
        with self.assertRaisesRegex(ValueError, "invalid samples"):
            sound.Audio(values, 44100)
