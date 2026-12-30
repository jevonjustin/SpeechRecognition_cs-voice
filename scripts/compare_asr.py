"""Bandingkan versi model ASR dengan cepat pada beberapa file WAV (16 kHz mono).

    eval_cs/.venv-eval/bin/python scripts/compare_asr.py rekaman1.wav rekaman2.wav
    eval_cs/.venv-eval/bin/python scripts/compare_asr.py --ref "i want to track my order" rekaman1.wav

Tiap varian (folder model + compute_type) mentranskripsi semua file dengan setelan dekode yang sama seperti
eval_offline.py (K3). Dicetak: teks, waktu dekode (ms) dan, bila --ref diberikan, WER.
"""
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
K2 = ROOT / "artifacts" / "asr" / "k2" / "run" / "artifacts"

# (nama, folder model, compute_type). Varian yang foldernya belum ada dilewati.
VARIANTS = [
    ("int8 (sekarang)", K2 / "ct2_model", "int8"),
    ("int8_float32", K2 / "ct2_model", "int8_float32"),
    ("float32 (konversi ulang)", K2 / "ct2_model_f32", "float32"),
    ("baseline int8", K2 / "ct2_baseline", "int8"),
]
DECODE = {"language": "en", "task": "transcribe", "beam_size": 3, "temperature": 0.0,
          "condition_on_previous_text": False, "vad_filter": False, "without_timestamps": True}


def norm(s: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9' ]", " ", s.lower()).split())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("wavs", nargs="+")
    ap.add_argument("--ref", nargs="*", default=None, help="teks referensi, satu per WAV (urutan sama)")
    ap.add_argument("--cpu-threads", type=int, default=4)
    args = ap.parse_args()

    import soundfile as sf
    from faster_whisper import WhisperModel

    audio = []
    for w in args.wavs:
        x, sr = sf.read(w, dtype="float32")
        if x.ndim > 1:
            x = x.mean(axis=1)
        if sr != 16000:
            raise SystemExit(f"{w}: sample rate {sr}, harus 16000")
        audio.append(x)

    wer = None
    if args.ref:
        import jiwer
        wer = jiwer.wer

    for name, mdir, ct in VARIANTS:
        if not (mdir / "model.bin").is_file():
            print(f"\n== {name}: dilewati ({mdir.name} belum ada)")
            continue
        model = WhisperModel(str(mdir), device="cpu", compute_type=ct, cpu_threads=args.cpu_threads)
        model.transcribe(audio[0], **DECODE)  # pemanasan
        print(f"\n== {name}  [{mdir.name}, {ct}]")
        for i, (w, x) in enumerate(zip(args.wavs, audio)):
            t0 = time.perf_counter()
            segs, _ = model.transcribe(x, **DECODE)
            text = " ".join(s.text.strip() for s in segs).strip()
            ms = (time.perf_counter() - t0) * 1000
            line = f"  {Path(w).name}: {ms:6.0f} ms | {text}"
            if wer and i < len(args.ref):
                line += f"  | WER {wer(norm(args.ref[i]), norm(text) or '-'):.2f}"
            print(line)
        del model


if __name__ == "__main__":
    main()
