"""Secret Agent errors must not hide an unexpected failure or an interruption."""
import struct
import unittest
from unittest.mock import patch

import numpy as np
from PIL import ImageFont
import torch

import spaghui_app
from nodes.secret_orion_creative_qr import implementation as qr
from nodes.secret_orion_text_to_image import implementation as lettering
from nodes.secret_orion_video_qr_reader import implementation as reader
from nodes.secret_pixel_millefeuille_encoder import implementation as pixels


class ImageErrorTests(unittest.TestCase):
    def test_only_capacity_errors_retry_qr(self):
        render = qr.OrionCreativeQR().create_artistic_qr
        args = ("test", 256, "Square", "Square", "black", "white", "black", 2)
        full = qr.segno.DataOverflowError("capacity")
        with patch.object(qr.segno, "make", side_effect=[full, qr.segno.make("test")]) as make:
            self.assertEqual(render(*args)[0].shape[-1], 3)
            self.assertEqual(make.call_count, 2)
        with patch.object(qr.segno, "make", side_effect=full), self.assertRaisesRegex(ValueError, "too long"):
            render(*args)
        with patch.object(qr.segno, "make", side_effect=RuntimeError) as make, self.assertRaises(RuntimeError):
            render(*args)
        make.assert_called_once()

    def test_font_fallback(self):
        render = lettering.OrionTextToImage().generate_text_image
        default = ImageFont.load_default()
        for font in ("Monospace", "Sans"):
            with patch.object(ImageFont, "truetype", side_effect=OSError), patch.object(
                    ImageFont, "load_default", return_value=default):
                self.assertEqual(tuple(render("test", 200, 80, 14, font, 4)[0].shape), (1, 80, 200, 3))
        with patch.object(ImageFont, "truetype", side_effect=RuntimeError), self.assertRaises(RuntimeError):
            render("test", 200, 80, 14, "Sans", 4)

    def test_bad_fragments_do_not_prevent_later_frames(self):
        fragments = {}
        scan = reader.OrionVideoQRReader()._scan_image
        with patch.object(reader, "zxingcpp") as scanner:
            for text in ("O4D|", "O4D|?|1|bad", "O4D|3|1|bad", "O4D|0|1|ok|ok", "O4D|0|1|duplicate"):
                scanner.read_barcodes.return_value = [scanner.result]
                scanner.result.text = text
                scan(None, fragments)
        self.assertEqual(fragments, {0: {"total": 1, "data": "ok|ok"}})

    def test_truncated_and_impossible_pixel_headers(self):
        def unpack(count, sizes):
            image = np.zeros((1, 1, count, 4), dtype=np.uint8)
            header = b"PMF2" + struct.pack("<qqqq", *sizes)
            image[0, 0, :12, :3] = np.frombuffer(header, dtype=np.uint8).reshape(12, 3)[:count]
            return pixels.unpack_pixels_to_bits(torch.from_numpy(image).float() / 255)[1]

        for count, sizes in [(2, [0]*4), (13, [-1, 0, 0, 0]), (13, [0, 0, 1, 1]), (13, [9, 0, 0, 0])]:
            self.assertIsInstance(unpack(count, sizes), str)
        self.assertEqual(unpack(14, [16, 0, 1, 8]), [16, 0, 1, 8])


class AudioErrorTests(unittest.TestCase):
    def test_audio_crypt_data_and_errors(self):
        import gzip
        from nodes.secret_audio_crypt_decoder import implementation as audio

        def decode(raw):
            samples = torch.tensor(list(raw), dtype=torch.float32) / 127.5 - 1
            return audio.AudioCryptDecoder().decode({"waveform": samples[None, None, :]})

        self.assertEqual(decode(gzip.compress(b"test"))[0], "test")
        self.assertEqual(decode(gzip.compress(b"\xff")), ("ÿ", "⚠️ Binary Data (Latin-1)"))
        self.assertIn("Incomplete", decode(gzip.compress(b"test")[:-1])[1])
        self.assertIn("Corrupted", decode(b"bad format")[1])
        with patch.object(audio, "decompress", side_effect=RuntimeError), self.assertRaises(RuntimeError):
            decode(b"bad format")

    def test_morse_silence_and_decoder_failure(self):
        from nodes.secret_audio_to_morse import implementation as morse

        analyze = morse.AudioToMorse().analyze_audio
        audio = {"waveform": torch.zeros(1, 1, 40), "sample_rate": 1000}
        self.assertEqual(analyze(audio, 0.5, 1), ("", ""))
        audio["waveform"][0, 0, 10:30] = 1
        self.assertEqual(analyze(audio, 0.5, 1), ("E", "."))
        with patch.object(morse.MorseToText, "decode", side_effect=RuntimeError), self.assertRaises(RuntimeError):
            analyze(audio, 0.5, 1)

    def test_wav_invalid_header_and_text(self):
        from nodes.secret_orion_audio_stegano_decrypt import implementation as wav

        extract = wav.OrionAudioSteganoDecrypt().extract_text
        audio = {"waveform": torch.zeros(72)}
        self.assertIn("Invalid audio header", extract(audio)[0])
        with patch.object(wav.struct, "unpack", side_effect=struct.error):
            self.assertIn("Header", extract(audio)[0])
        with patch.object(wav.struct, "unpack", return_value=(b"O4DA", 1)):
            audio["waveform"][64:] = 1 / 32767
            self.assertIn("Error decoding UTF-8", extract(audio)[0])

    def test_fsk_never_reports_partial_text_as_success(self):
        from nodes.secret_orion_robust_audio_encoder.implementation import OrionModemEngine

        decode = OrionModemEngine._decode_message
        self.assertEqual(decode(b"\x00\x02ok"), ("ok", "FSK Success"))
        self.assertIsNone(decode(b"\x00\x02a")[0])
        self.assertEqual(decode(b"\x00\x02a\xff"), (None, "UTF-8 Error"))
