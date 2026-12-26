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


class PacketErrorTests(unittest.TestCase):
    def test_ofdm_valid_corrupt_and_missing_packets(self):
        from nodes.secret_text_to_ofdm import implementation as ofdm

        modem = ofdm.OrionOFDMModemFinal()
        signal = np.pad(modem.encode("café"), (200, 0))
        self.assertEqual(modem.decode(signal)[0], "café")
        with patch.object(modem.rs, "decode", side_effect=ofdm.reedsolo.ReedSolomonError()):
            self.assertIn("Decoded: 0", modem.decode(signal)[1])
        with patch.object(modem.rs, "decode", side_effect=RuntimeError), self.assertRaises(RuntimeError):
            modem.decode(signal)
        for index, content, error in [(1, b"", "Missing packets"), (0, b"", "Header missing"),
                                      (0, b"\x00\x00\x00\x02a", "Incomplete"),
                                      (0, b"\x00\x00\x00\x02a\xff", "Invalid UTF-8")]:
            packet = index.to_bytes(2, "big") + content
            with patch.object(modem.rs, "decode", return_value=(packet, None, None)):
                status = modem.decode(signal)[1]
                self.assertIn(error, status)
                self.assertNotIn("Sequence complete", status)

    def test_spectral_length_and_encoding(self):
        from nodes.secret_text_to_spectral import implementation as spectral

        modem = spectral.OrionHighDensityModemV27()

        def decode(data):
            return modem._decode_blocks([modem.rs.encode(data)])

        self.assertEqual(decode(struct.pack(">I", 2) + b"okpadding")[0], "ok")
        self.assertIn("Incomplete", decode(struct.pack(">I", 5) + b"abc")[1])
        self.assertIn("header", decode(b"ab")[1])
        text, status = decode(struct.pack(">I", 1) + b"\xff")
        self.assertEqual(text, "ÿ")
        self.assertIn("Latin-1", status)

    def test_spectral_lost_block_cannot_be_replaced_by_padding(self):
        from nodes.secret_text_to_spectral import implementation as spectral

        modem = spectral.OrionHighDensityModemV27()
        chunk = bytes(modem.max_block_size)
        results = [(struct.pack(">I", 3) + b"a", None, None),
                   spectral.reedsolo.ReedSolomonError(), (b"xx", None, None)]
        with patch.object(modem.rs, "decode", side_effect=results) as decode:
            text, status = modem._decode_blocks([chunk] * 3)
            self.assertEqual(text, "")
            self.assertIn("block 2", status)
            self.assertEqual(decode.call_count, 2)
        with patch.object(modem.rs, "decode", side_effect=RuntimeError), self.assertRaises(RuntimeError):
            modem._decode_blocks([chunk])
        with patch.object(modem.rs, "encode", side_effect=RuntimeError) as encode, self.assertRaises(RuntimeError):
            modem.encode("test")
        encode.assert_called_once()

    def test_spectral_padding_retry_only_for_short_blocks(self):
        from nodes.secret_text_to_spectral import implementation as spectral

        modem = spectral.OrionHighDensityModemV27()
        encode = modem.rs.encode
        blocks = []

        def require_full_block(block):
            blocks.append(bytes(block))
            if len(block) < modem.data_per_block:
                raise ValueError("short block")
            return encode(block)

        with patch.object(modem.rs, "encode", side_effect=require_full_block):
            modem.encode("test")
        self.assertLess(len(blocks[-2]), modem.data_per_block)
        self.assertEqual(blocks[-1], blocks[-2].ljust(modem.data_per_block, b"\x00"))
        with patch.object(modem.rs, "encode", side_effect=ValueError) as fail, self.assertRaises(ValueError):
            modem.encode("test")
        fail.assert_called_once()


class PayloadErrorTests(unittest.TestCase):
    def test_smart_conversion_is_all_or_nothing(self):
        from nodes.secret_decimal_cipher_v9.implementation import DecimalCipherV9

        node = DecimalCipherV9()
        args = ("invalid", "test", "Decrypt", "Enabled", False, "Base64", 0)
        self.assertIn("ERREUR", node.process(*args)[0])
        for raw, expected in [("65 66", "AB"), ("65 hello", "65 hello"), ("55296", "55296"),
                              ("9999999999999999999999", "9999999999999999999999")]:
            with patch.object(node, "_decrypt", return_value=raw.encode()):
                self.assertEqual(node.process(*args), (expected,))
        with patch.object(node, "_decrypt", side_effect=ValueError("private")):
            self.assertNotIn("private", node.process(*args)[0])
        with patch.object(node, "_decrypt", side_effect=RuntimeError), self.assertRaises(RuntimeError):
            node.process(*args)

    def test_embedded_image_errors_and_unexpected_failures(self):
        from nodes.secret_orion_stego_extract import implementation as stego

        extract = stego.OrionStegoExtract().extract
        image = torch.zeros((1, 32, 32, 3))
        header = (1, 1, 1, 0, b"", b"", b"", 1)
        with patch.object(stego, "_parse_header", return_value=header), patch.object(stego, "decrypt_data") as read:
            read.return_value = b"bad image"
            result, status = extract(image, "test")
            self.assertEqual(result.shape, (1, 64, 64, 3))
            self.assertIn("corrompue", status)
            read.side_effect = ValueError("private")
            self.assertNotIn("private", extract(image, "test")[1])
            for failure in (RuntimeError, KeyboardInterrupt):
                read.side_effect = failure
                with self.assertRaises(failure):
                    extract(image, "test")

    def test_super_stego_missing_and_corrupt_images(self):
        from nodes.secret_orion_super_stego_embed import implementation as pack
        from nodes.secret_orion_super_stego_extract import implementation as vault

        extract = vault.OrionSuperStegoExtract().execute
        data = pack.pack_payload(["test"], [None, torch.ones((1, 3, 5, 3))], "PNG", 90)
        with patch.object(vault, "extract_bits", return_value=data) as read:
            result = extract(None, "test")
            self.assertEqual(len(result), 15)
            self.assertEqual(result[0], "test")
            self.assertEqual(result[11].shape, (1, 3, 5, 3))
            read.return_value = data[:-1]
            self.assertIn("incomplete", extract(None, "test")[-1])
            read.return_value = data
            with patch.object(vault, "unpack_payload", return_value=([], [None, b"bad image"])):
                self.assertIn("image 2", extract(None, "test")[-1])
            read.side_effect = ValueError("private")
            self.assertNotIn("private", extract(None, "test")[-1])
            read.reset_mock()
            read.side_effect = RuntimeError
            with self.assertRaises(RuntimeError):
                extract(None, "test")
            read.assert_called_once()

    def test_secret_agent_never_catches_every_exception(self):
        import ast
        from pathlib import Path

        nodes = Path(__file__).resolve().parents[2] / "nodes"
        sources = list(nodes.glob("secret_*/implementation.py"))
        self.assertTrue(sources)
        for path in sources:
            tree = ast.parse(path.read_text(encoding="utf-8-sig"))
            for handler in ast.walk(tree):
                if isinstance(handler, ast.ExceptHandler):
                    self.assertIsNotNone(handler.type, f"{path.parent.name}:{handler.lineno}")
