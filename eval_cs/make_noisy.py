"""Campur noise DEMAND ke rekaman bersih pada SNR terkontrol (deterministik).

Metode (semua parameter bisa diubah lewat CLI dan dicatat di CSV + meta.json):

1. Deteksi frame aktif (untuk RMS ucapan). Rekaman diawali ~0.5 s hening, jadi RMS seluruh file
   akan meremehkan level ucapan. Dipilih detektor energi sederhana (bukan P.56 penuh) karena
   deterministik, mudah dijelaskan, dan cukup untuk rekaman satu pembicara di ruangan tenang:
   - frame 30 ms, hop 10 ms; energi frame E_i = 10*log10(mean(x^2) + eps) dB (x float [-1,1]).
   - lantai noise = persentil ke-10 dari E_i (rekaman punya hening awal dan hening antar kata).
   - frame aktif = E_i > lantai + margin (15 dB) DAN E_i > E_max - dynamic_range (40 dB).
   - hangover: tiap frame aktif diperluas ke hangover (5) frame sesudahnya (50 ms) agar ekor kata
     tidak terpotong.
   - fallback: bila frame aktif < min_active (10 frame = 100 ms), semua frame dengan
     E_i > E_max - 30 dB dipakai; bila masih < min_active, seluruh file dipakai. Fallback dicatat.
   Sampel aktif = gabungan jendela frame aktif.
2. Segmen noise: offset awal dipilih seragam di [0, noise_len - clip_len] oleh
   np.random.default_rng(seed dari sha256(f"{seed}|{speaker}|{id}")). Tidak bergantung urutan
   pemrosesan. Offset SAMA untuk semua SNR pada satu file; hanya gain yang berbeda.
3. RMS noise acuan dihitung pada sampel noise yang sejajar dengan sampel aktif ucapan (indeks
   sampel sama), sehingga SNR tepat pada daerah ucapan.
4. gain = rms_speech_aktif / (rms_noise_acuan * 10**(snr/20)); mix = clean + gain * noise.
5. Clipping: bila ada |mix| di atas rentang int16 (32767/32768), seluruh mix diskala turun
   (clip_scale < 1); SNR tidak berubah karena ucapan dan noise ikut diskala.
6. SNR aktual diukur dari array yang benar-benar ditulis (setelah kuantisasi int16):
   ucapan = clean * clip_scale, noise = mix_int16 - ucapan; SNR aktif = 20*log10(rms ucapan aktif /
   rms noise aktif); SNR global dihitung atas seluruh file sebagai pembanding.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common

INT16_LIMIT = 32767.0 / 32768.0
EPS = 1e-12


def frame_energies_db(x: np.ndarray, win: int, hop: int) -> np.ndarray:
    if len(x) < win:
        return np.array([10 * np.log10(np.mean(x.astype(np.float64) ** 2) + EPS)])
    n = 1 + (len(x) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    fr = x[idx].astype(np.float64)
    return 10 * np.log10(np.mean(fr**2, axis=1) + EPS)


def active_mask(x, sr, frame_ms, hop_ms, floor_pct, margin_db, range_db, hangover, min_active):
    """Return (sample_mask bool[len(x)], n_frames, n_active_frames, fallback str)."""
    win = round(sr * frame_ms / 1000)
    hop = round(sr * hop_ms / 1000)
    e = frame_energies_db(x, win, hop)
    n = len(e)
    emax = e.max()
    floor = np.percentile(e, floor_pct)
    act = (e > floor + margin_db) & (e > emax - range_db)
    if hangover > 0:
        out = act.copy()
        for k in range(1, hangover + 1):
            out[k:] |= act[:-k]
        act = out
    fallback = "none"
    if act.sum() < min_active:
        act = e > emax - 30.0
        fallback = "top30db"
        if act.sum() < min_active:
            act = np.ones(n, dtype=bool)
            fallback = "all_frames"
    mask = np.zeros(len(x), dtype=bool)
    for i in np.flatnonzero(act):
        mask[i * hop: i * hop + win] = True
    return mask, n, int(act.sum()), fallback


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)))


def db(a: float, b: float) -> float:
    return float(20 * np.log10((a + EPS) / (b + EPS)))


def file_rng(seed: int, speaker: str, sid: str) -> np.random.Generator:
    h = hashlib.sha256(f"{seed}|{speaker}|{sid}".encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "big"))


def load_checked_wav(path: Path, what: str):
    import soundfile as sf

    info = sf.info(str(path))
    if info.samplerate != common.SAMPLE_RATE or info.channels != 1:
        raise ValueError(
            f"{what} {path} harus 16 kHz mono, ternyata {info.samplerate} Hz, "
            f"{info.channels} kanal (tidak dikonversi diam-diam)")
    x, _ = common.read_wav_float(path)
    return x


def inside(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speakers", nargs="+", default=None, help="default: semua folder di recordings/")
    ap.add_argument("--snrs", nargs="+", type=float, default=[10, 5])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--noise", type=Path, default=common.NOISE_FILE)
    ap.add_argument("--out-dir", type=Path, default=common.DERIVED)
    ap.add_argument("--results-dir", type=Path, default=common.RESULTS / "noisy",
                    help="folder untuk noisy_mix.csv + noisy_mix.meta.json")
    ap.add_argument("--frame-ms", type=float, default=30.0)
    ap.add_argument("--hop-ms", type=float, default=10.0)
    ap.add_argument("--floor-percentile", type=float, default=10.0)
    ap.add_argument("--margin-db", type=float, default=15.0)
    ap.add_argument("--dynamic-range-db", type=float, default=40.0)
    ap.add_argument("--hangover-frames", type=int, default=5)
    ap.add_argument("--min-active-frames", type=int, default=10)
    ap.add_argument("--limit", type=int, default=None, help="proses N rekaman pertama per pembicara (smoke)")
    ap.add_argument("--dry-run", action="store_true", help="hitung saja; tidak menulis WAV/CSV")
    a = ap.parse_args(argv)

    out_dir = a.out_dir.resolve()
    for forbidden in (common.RECORDINGS, common.NOISE_FILE.parent):
        if inside(out_dir, forbidden) or inside(forbidden, out_dir):
            print(f"ERROR: --out-dir {out_dir} bertumpuk dengan {forbidden}; ditolak.", file=sys.stderr)
            return 2
    if not a.noise.is_file():
        print(f"ERROR: file noise tidak ada: {a.noise}", file=sys.stderr)
        return 2
    try:
        noise = load_checked_wav(a.noise, "noise")
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    noise_sha = common.sha256_file(a.noise)

    speakers = a.speakers or common.list_speakers()
    if not speakers:
        print("ERROR: tidak ada pembicara di recordings/", file=sys.stderr)
        return 2
    sentences = common.load_sentences()
    params = {k: getattr(a, k) for k in (
        "snrs", "seed", "frame_ms", "hop_ms", "floor_percentile", "margin_db",
        "dynamic_range_db", "hangover_frames", "min_active_frames")}
    params["noise_file"] = str(a.noise)
    params["noise_sha256"] = noise_sha
    params["method"] = "energy VAD (percentile floor + margin + dynamic range + hangover)"

    rows = []
    for spk in speakers:
        done = 0
        for s in sentences:
            sid = s["id"]
            wav = common.RECORDINGS / spk / f"{sid}.wav"
            if not wav.is_file():
                print(f"lewati (tidak ada): {wav}", file=sys.stderr)
                continue
            if a.limit is not None and done >= a.limit:
                break
            done += 1
            clean = load_checked_wav(wav, "rekaman")
            n = len(clean)
            if n > len(noise):
                print(f"ERROR: rekaman {wav} lebih panjang dari noise", file=sys.stderr)
                return 2
            mask, n_frames, n_active, fb = active_mask(
                clean, common.SAMPLE_RATE, a.frame_ms, a.hop_ms, a.floor_percentile,
                a.margin_db, a.dynamic_range_db, a.hangover_frames, a.min_active_frames)
            off = int(file_rng(a.seed, spk, sid).integers(0, len(noise) - n + 1))
            seg = noise[off: off + n].astype(np.float64)
            rs = rms(clean[mask])
            rn = rms(seg[mask])
            if rs <= 0 or rn <= 0:
                print(f"ERROR: RMS nol pada {wav} (ucapan {rs}, noise {rn})", file=sys.stderr)
                return 2
            for snr in a.snrs:
                cond = f"snr{int(snr) if float(snr).is_integer() else snr}"
                gain = rs / (rn * 10 ** (snr / 20))
                mix = clean.astype(np.float64) + gain * seg
                peak = float(np.max(np.abs(mix)))
                n_clipped = int(np.sum(np.abs(mix) > INT16_LIMIT))
                scale = INT16_LIMIT / peak if peak > INT16_LIMIT else 1.0
                mix *= scale
                q = np.clip(np.round(mix * 32768.0), -32768, 32767).astype(np.int16)
                written = q.astype(np.float64) / 32768.0
                sig = clean.astype(np.float64) * scale
                nz = written - sig
                out = out_dir / cond / spk / f"{sid}.wav"
                if not a.dry_run:
                    common.write_wav_int16(out, q)
                rows.append({
                    "speaker": spk, "id": sid, "condition": cond, "snr_target_db": snr,
                    "snr_actual_active_db": db(rms(sig[mask]), rms(nz[mask])),
                    "snr_global_db": db(rms(sig), rms(nz)),
                    "noise_file": a.noise.name, "noise_sha256": noise_sha,
                    "noise_offset_samples": off, "noise_offset_s": off / common.SAMPLE_RATE,
                    "clip_len_samples": n, "duration_s": n / common.SAMPLE_RATE,
                    "gain": gain, "clip_scale": scale, "n_clipped": n_clipped,
                    "n_active_frames": n_active, "n_frames": n_frames,
                    "active_fraction": n_active / n_frames, "vad_fallback": fb,
                    "seed": a.seed, "frame_ms": a.frame_ms, "hop_ms": a.hop_ms,
                    "floor_percentile": a.floor_percentile, "margin_db": a.margin_db,
                    "dynamic_range_db": a.dynamic_range_db, "hangover_frames": a.hangover_frames,
                    "min_active_frames": a.min_active_frames,
                    "output_file": str(out),
                })

    print(f"{len(rows)} baris ({len({(r['speaker'], r['id']) for r in rows})} rekaman x {len(a.snrs)} SNR)")
    if a.dry_run:
        print("dry-run: tidak ada file ditulis")
        return 0
    csv_path = a.results_dir / "noisy_mix.csv"
    common.write_results(rows, csv_path, meta=params, cpu_threads="n/a (single-thread numpy)")
    print(f"CSV: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
