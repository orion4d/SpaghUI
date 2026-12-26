# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
import torch
import numpy as np
import scipy.signal
import reedsolo
import os
import media_files as folder_paths
import soundfile as sf
import struct
import re
from datetime import datetime

class OrionHighDensityModemV27:
    """
    Orion Spectral Core V27.
    - Core Logic : Identique à V26 (Gold Master).
    - Ajout : Support natif de l'export FLAC (Lossless Compression).
    - Robustesse : Armored Transport + Header-First.
    """
    def __init__(self, sample_rate=44100, fec_bytes=32):
        self.fs = sample_rate
        self.n_fft = 4096 
        self.cp = 1024 
        
        self.start_bin = 40 
        self.carriers = 1024 
        
        self.fec_n = int(fec_bytes)
        self.max_block_size = 255
        self.data_per_block = self.max_block_size - self.fec_n
        
        self.sync_duration = 0.2
        self.silence = int(0.2 * self.fs)
        self.rs = reedsolo.RSCodec(self.fec_n)

    def _gen_chirp(self):
        t = np.linspace(0, self.sync_duration, int(self.fs * self.sync_duration))
        return scipy.signal.chirp(t, 1000, self.sync_duration, 6000, method='linear') * 0.5

    def encode(self, text_data):
        if isinstance(text_data, str):
            raw_bytes = text_data.encode('utf-8')
        else:
            raw_bytes = text_data
            
        # 1. Payload
        data_len = len(raw_bytes)
        header = struct.pack('>I', data_len)
        payload = header + raw_bytes
        
        # 2. Armor
        armor_blocks = 6
        armor_size = self.data_per_block * armor_blocks
        armor_data = os.urandom(armor_size)
        full_stream = payload + armor_data
        
        # 3. Reed-Solomon
        blocks = []
        for i in range(0, len(full_stream), self.data_per_block):
            blocks.append(full_stream[i:i + self.data_per_block])

        encoded_stream = bytearray()
        print(f"🛡️ Spectral V27: Encoding {data_len} bytes. Exporting...")
        
        for block in blocks:
            try:
                enc = self.rs.encode(block)
            except ValueError:
                if len(block) >= self.data_per_block:
                    raise
                enc = self.rs.encode(block.ljust(self.data_per_block, b"\0"))
            encoded_stream.extend(enc)

        # 4. QPSK
        byte_arr = np.frombuffer(encoded_stream, dtype=np.uint8)
        bits = np.unpackbits(byte_arr)
        if len(bits) % 2 != 0: bits = np.append(bits, 0)
        
        symbols_idx = bits[0::2] * 2 + bits[1::2]
        qpsk_syms = np.exp(1j * (np.pi/4 + symbols_idx * (np.pi/2)))
        
        # 5. Grid
        num_syms = len(qpsk_syms)
        rows_needed = int(np.ceil(num_syms / self.carriers))
        total_slots = rows_needed * self.carriers
        padding = np.ones(total_slots - num_syms, dtype=complex)
        full_syms = np.concatenate([qpsk_syms, padding])
        data_grid = full_syms.reshape(rows_needed, self.carriers)
        
        # 6. Diff
        final_rows = []
        current_ref = np.ones(self.carriers, dtype=complex)
        final_rows.append(current_ref)
        for row in data_grid:
            next_row = current_ref * row
            final_rows.append(next_row)
            current_ref = next_row

        # 7. OFDM
        audio_frames = []
        usable_bins = np.arange(self.start_bin, self.start_bin + self.carriers)
        
        for row in final_rows:
            spectrum = np.zeros(self.n_fft, dtype=complex)
            spectrum[usable_bins] = row
            spectrum[-usable_bins] = np.conj(row)
            time_signal = np.fft.ifft(spectrum).real
            with_cp = np.concatenate([time_signal[-self.cp:], time_signal])
            audio_frames.extend(with_cp)

        # 8. Assembly
        sync = self._gen_chirp()
        silence_arr = np.zeros(self.silence)
        tail = np.zeros(self.fs * 2) 
        full_sig = np.concatenate([silence_arr, sync, silence_arr, audio_frames, tail])
        
        m = np.max(np.abs(full_sig))
        if m > 0: full_sig = full_sig / m * 0.9
        return full_sig

    def decode(self, audio_signal):
        sync_ref = self._gen_chirp()
        corr = scipy.signal.correlate(audio_signal, sync_ref, mode='valid')
        corr_mag = np.abs(corr)
        peak_idx = np.argmax(corr_mag)
        
        if corr_mag[peak_idx] < 0.15:
            return "", "❌ No Sync Signal"

        data_start = peak_idx + len(sync_ref) + self.silence
        print(f"🔍 V27 Sync Found at sample {peak_idx}.")
        
        safety_pad = np.zeros(self.n_fft * 10)
        audio_padded = np.concatenate([audio_signal, safety_pad])
        
        sym_len = self.n_fft + self.cp
        usable_bins = np.arange(self.start_bin, self.start_bin + self.carriers)
        
        rx_rows = []
        curr = data_start
        max_read = len(audio_signal) + self.fs 
        
        while curr + sym_len < len(audio_padded):
            if curr > max_read: break
            chunk = audio_padded[curr : curr + sym_len]
            fft_in = chunk[-self.n_fft:]
            spec = np.fft.fft(fft_in)
            rx_rows.append(spec[usable_bins])
            curr += sym_len
            
        rx_rows = np.array(rx_rows)
        if len(rx_rows) < 2: return "", "❌ Signal Empty"
        
        demod_syms = []
        for i in range(len(rx_rows) - 1):
            ref = rx_rows[i]
            sig = rx_rows[i+1]
            demod_syms.extend(sig * np.conj(ref))
            
        angles = np.angle(np.array(demod_syms))
        angles = np.mod(angles, 2*np.pi)
        idxs = np.clip((angles / (np.pi/2)).astype(int), 0, 3)
        
        bits_out = []
        for val in idxs:
            bits_out.extend([(val >> 1) & 1, val & 1])
            
        bits = np.array(bits_out, dtype=np.uint8)
        num_bytes = len(bits) // 8
        raw_bytes = np.packbits(bits[:num_bytes*8]).tobytes()
        
        block_size = self.max_block_size
        chunks = [raw_bytes[i:i+block_size] for i in range(0, len(raw_bytes), block_size)]
        
        return self._decode_blocks(chunks)

    def _decode_blocks(self, chunks):
        final_data = bytearray()
        expected_len = None
        for i, chunk in enumerate(chunks):
            # Blocks have no index. Skipping one would shift the rest, including
            # random padding, into the message.
            if len(chunk) < self.fec_n:
                return "", f"❌ Incomplete block {i + 1}"
            try:
                data, _, _ = self.rs.decode(chunk)
            except reedsolo.ReedSolomonError:
                return "", f"❌ Unrecoverable data block {i + 1}"

            if i == 0:
                if len(data) < 4:
                    return "", "❌ Incomplete header"
                expected_len = struct.unpack(">I", data[:4])[0]
                data = data[4:]
            final_data.extend(data)
            if len(final_data) >= expected_len:
                payload = final_data[:expected_len]
                try:
                    text = payload.decode("utf-8")
                except UnicodeDecodeError:
                    return payload.decode("latin-1"), "⚠️ Invalid UTF-8 (Latin-1 fallback)"
                return text, f"✅ OK ({i + 1} Blocks)"

        if expected_len is None:
            return "", "❌ No Data Decoded"
        return "", f"❌ Incomplete ({len(final_data)}/{expected_len})"

# --- NODES ---

class TextToSpectral:

    def encode_and_save(self, text, fec_strength, export_format, filename_prefix, sub_folder, add_timestamp):
        modem = OrionHighDensityModemV27(sample_rate=44100, fec_bytes=fec_strength)
        sig = modem.encode(text)
        
        output_dir = folder_paths.get_output_directory()
        full_output_dir = os.path.join(output_dir, sub_folder)
        if not os.path.exists(full_output_dir): os.makedirs(full_output_dir)

        filename = filename_prefix
        if add_timestamp == "Enabled":
            filename += f"_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
        
        # --- GESTION FORMAT (WAV vs FLAC) ---
        if export_format == "FLAC (Compressed)":
            file_path = os.path.join(full_output_dir, f"{filename}.flac")
            print(f"💾 Saving FLAC: {file_path}")
            # FLAC supporte le 24-bit, très efficace
            sf.write(file_path, sig, 44100, format='FLAC', subtype='PCM_24')
        else:
            file_path = os.path.join(full_output_dir, f"{filename}.wav")
            print(f"💾 Saving WAV: {file_path}")
            sf.write(file_path, sig, 44100, subtype='PCM_24')

        waveform = torch.from_numpy(sig.astype(np.float32)).unsqueeze(0).unsqueeze(0)
        return ({"waveform": waveform, "sample_rate": 44100}, file_path)
