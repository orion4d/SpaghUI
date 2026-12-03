# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
import torch
import numpy as np
import scipy.signal
import reedsolo
import struct

class OrionOFDMModemFinal:
    """
    Modem OFDM V2 - Robust Packet Sequencing.
    Ajoute un index (2 bytes) à chaque paquet pour garantir l'ordre
    et détecter les paquets manquants.
    """
    def __init__(self, sample_rate=44100, carriers=64, fec_bytes=16):
        self.fs = sample_rate
        self.carriers = carriers 
        self.n_fft = 512 
        self.cp = 128    
        self.fec_n = int(fec_bytes)
        
        # V2: On réserve 2 bytes pour l'index du paquet
        # Chunk total = 64 bytes. (2 bytes Index + 62 bytes Data)
        self.raw_chunk_size = 64
        self.data_payload_size = self.raw_chunk_size - 2 
        
        self.sync_duration = 0.08
        self.silence = int(0.015 * self.fs)
        self.rs = reedsolo.RSCodec(self.fec_n)

    def _gen_chirp(self):
        t = np.linspace(0, self.sync_duration, int(self.fs * self.sync_duration))
        return scipy.signal.chirp(t, 600, self.sync_duration, 3000, method='linear') * 0.5

    # ==============================
    # ENCODE V2
    # ==============================
    def encode(self, text_data):
        if isinstance(text_data, str):
            data_bytes = text_data.encode('utf-8')
        else:
            data_bytes = text_data

        # Header Longueur Totale (4 bytes)
        data_bytes = len(data_bytes).to_bytes(4, 'big') + data_bytes

        # Découpage en morceaux plus petits pour laisser place à l'index
        chunks = [data_bytes[i:i + self.data_payload_size] for i in range(0, len(data_bytes), self.data_payload_size)]
        
        full_audio = []
        sync_signal = self._gen_chirp()

        for idx, chunk in enumerate(chunks):
            # 1. Construction du paquet structuré : [Index (2 bytes)] + [Data (var)]
            # Si c'est le dernier chunk, il peut être court, on le paddra plus tard
            packet_header = struct.pack('>H', idx) # Index sur 2 bytes (max 65535 paquets)
            raw_payload = packet_header + chunk
            
            # 2. Padding pour atteindre exactement 64 bytes avant FEC
            if len(raw_payload) < self.raw_chunk_size:
                raw_payload += b'\0' * (self.raw_chunk_size - len(raw_payload))

            # 3. Reed-Solomon (Ajoute FEC)
            encoded_chunk = self.rs.encode(raw_payload)

            # 4. Modulation OFDM (BPSK)
            bits = np.unpackbits(np.frombuffer(encoded_chunk, dtype=np.uint8))
            bpsk_syms = 1.0 - 2.0 * bits
            
            rows_needed = int(np.ceil(len(bpsk_syms) / self.carriers))
            total_slots = rows_needed * self.carriers
            
            grid = np.ones(total_slots, dtype=complex)
            grid[:len(bpsk_syms)] = bpsk_syms
            data_grid = grid.reshape(rows_needed, self.carriers)
            
            final_rows = []
            current_ref = np.ones(self.carriers, dtype=complex)
            final_rows.append(current_ref)
            
            for row in data_grid:
                next_row = current_ref * row
                final_rows.append(next_row)
                current_ref = next_row

            packet_audio = []
            start_bin = 12
            usable_bins = np.arange(start_bin, start_bin + self.carriers)

            for row in final_rows:
                spectrum = np.zeros(self.n_fft, dtype=complex)
                spectrum[usable_bins] = row
                spectrum[self.n_fft - usable_bins] = np.conj(row)

                time_dom = np.fft.ifft(spectrum).real
                packet_audio.extend(np.concatenate([time_dom[-self.cp:], time_dom]))

            full_audio.extend(sync_signal)
            full_audio.extend(np.zeros(self.silence))
            full_audio.extend(packet_audio)
            full_audio.extend(np.zeros(self.silence))

        full_audio.extend(np.zeros(int(self.fs * 0.2)))

        sig_out = np.array(full_audio)
        m = np.max(np.abs(sig_out))
        if m > 0: sig_out = sig_out / m * 0.92

        return sig_out

    # ==============================
    # DECODE V2
    # ==============================
    def decode(self, audio_signal):
        pad_safety = np.zeros(int(self.fs * 0.5))
        audio_signal = np.concatenate((audio_signal, pad_safety))

        sync_ref = self._gen_chirp()
        corr = scipy.signal.correlate(audio_signal, sync_ref, mode='valid')
        corr_mag = np.abs(corr)

        # Seuil abaissé (0.5 -> 0.25) pour capter les signaux faibles
        threshold = np.max(corr_mag) * 0.25
        peaks, _ = scipy.signal.find_peaks(
            corr_mag,
            height=threshold,
            distance=int(self.fs * 0.1)
        )

        decoded_chunks = {} # Stockage : {index: data}
        total_errors = 0
        
        sym_len = self.n_fft + self.cp
        total_bytes = self.raw_chunk_size + self.fec_n
        total_bits = total_bytes * 8
        n_data_rows = int(np.ceil(total_bits / self.carriers))
        total_rows = n_data_rows + 1 
        
        start_bin = 12
        usable_bins = np.arange(start_bin, start_bin + self.carriers)

        for p_idx in peaks:
            start_pos = p_idx + len(sync_ref) + self.silence
            total_len = total_rows * sym_len

            if start_pos + total_len > len(audio_signal): break
            
            raw_packet = audio_signal[start_pos : start_pos + total_len]
            
            rx_grid = []
            for b in range(total_rows):
                blk_full = raw_packet[b*sym_len : (b+1)*sym_len]
                fft_in = blk_full[self.cp:self.cp+self.n_fft]
                spec = np.fft.fft(fft_in)
                rx_grid.append(spec[usable_bins])

            rx_grid = np.array(rx_grid)
            bpsk_bits = []

            for r in range(n_data_rows):
                ref = rx_grid[r]
                sig = rx_grid[r+1]
                decoded_sym = sig * np.conj(ref)
                # Décision soft/hard simple
                bits = (decoded_sym.real < 0).astype(np.uint8)
                bpsk_bits.extend(bits)

            byte_data = np.packbits(bpsk_bits).tobytes()
            candidate = byte_data[:self.raw_chunk_size + self.fec_n]

            try:
                # RS Decode
                dec, _, _ = self.rs.decode(candidate)
                
                # Extraction Index V2
                # [Index (2)][Data (62)]
                if len(dec) >= 2:
                    pkt_idx = int.from_bytes(dec[:2], 'big')
                    pkt_data = dec[2:]
                    decoded_chunks[pkt_idx] = pkt_data
                
            except:
                total_errors += 1

        # Reconstitution Ordonnée
        if not decoded_chunks:
            return "<Empty Signal>", f"Packets detected: {len(peaks)} | Decoded: 0 (signal too weak or noisy)"

        sorted_indices = sorted(decoded_chunks.keys())
        # Vérification continuité
        missing_packets = []
        if sorted_indices:
            max_idx = sorted_indices[-1]
            for i in range(max_idx + 1):
                if i not in decoded_chunks: missing_packets.append(str(i))

        recovered_bytes = bytearray()
        for idx in sorted_indices:
            recovered_bytes.extend(decoded_chunks[idx])

        status = f"Received: {len(decoded_chunks)} packets | FEC errors: {total_errors}"
        if missing_packets:
            status += f" | ⚠️ MANQUE: {','.join(missing_packets)}"
        else:
            status += " | ✅ Sequence complete"

        try:
            if len(recovered_bytes) >= 4:
                real_len = int.from_bytes(recovered_bytes[:4], 'big')
                # Sécurité bounds
                if real_len > len(recovered_bytes) - 4:
                    return f"<Partial Data: {len(recovered_bytes)-4}/{real_len} bytes>", status
                    
                clean_data = recovered_bytes[4:4+real_len]
                final_str = clean_data.decode('utf-8', errors='ignore')
                return final_str, status
            else:
                return "<Header Missing>", status
        except Exception as e:
            return f"<Decode Error: {e}>", status


class TextToOFDM:

    def encode(self, text, fec_strength):
        modem = OrionOFDMModemFinal(fec_bytes=fec_strength)
        sig = modem.encode(text)
        waveform = torch.from_numpy(sig.astype(np.float32)).unsqueeze(0).unsqueeze(0)
        return ({"waveform": waveform, "sample_rate": 44100},)
