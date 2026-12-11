"""Evaluasi ASR offline (CT2 int8, CPU) pada rekaman eval_cs: kondisi clean/snr10/snr5 x baseline/finetuned.

Dekoding disalin dari K3 (asr_kaggle/k3_ct2_eval/asr-whisper-k3-ct2-eval.ipynb, fungsi ct2_predictions,
identik dengan asr_kaggle/_vendor/nb02_c8.py.txt baris 168-183):
  WhisperModel(dir, device='cpu', compute_type='int8', cpu_threads=N, num_workers=1, local_files_only=True)
  transcribe(wave, language='en', task='transcribe', beam_size=3, temperature=0.0,
             condition_on_previous_text=False, vad_filter=False, without_timestamps=True,
             word_timestamps=False, max_new_tokens=440, compression_ratio_threshold=None,
             log_prob_threshold=None, no_speech_threshold=None)
  teks = ' '.join(s.text.strip() for s in segments).strip()
Waktu inferensi = perf_counter sekitar transcribe() + konsumsi penuh generator segmen. Audio dimuat
sebelum timer. Warm-up 1 file per model (dikeluarkan dari hasil). WER dihitung di summarize.py.
Jalan di .venv-eval maupun .venv-live (hanya stdlib + numpy + faster_whisper + transformers).
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common

MODEL_DIRS = {"baseline": common.CT2_BASELINE, "finetuned": common.CT2_FINETUNED}

# Sama dengan K3 (kecuali tidak ada yang diubah); dicatat di meta.
DECODE_KWARGS = {
    "language": "en", "task": "transcribe", "beam_size": 3, "temperature": 0.0,
    "condition_on_previous_text": False, "vad_filter": False, "without_timestamps": True,
    "word_timestamps": False, "max_new_tokens": 440, "compression_ratio_threshold": None,
    "log_prob_threshold": None, "no_speech_threshold": None,
}


def model_sha(d: Path) -> dict:
    out = {"model_bin_sha256": common.sha256_file(d / "model.bin")}
    ec = d / "export_complete.json"
    if ec.is_file():
        try:
            with open(ec, encoding="utf-8") as f:
                out["export_complete_model_sha256"] = json.load(f).get("model_sha256")
        except (OSError, ValueError):
            out["export_complete_model_sha256"] = "UNREADABLE"
    return out


def transcribe_one(model, wave) -> tuple[str, list, float]:
    t0 = time.perf_counter()
    gen, _info = model.transcribe(wave, **DECODE_KWARGS)
    segs = list(gen)
    elapsed = time.perf_counter() - t0
    text = " ".join(s.text.strip() for s in segs).strip()
    return text, segs, elapsed


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--speakers", nargs="+", default=None, help="default: semua di recordings")
    ap.add_argument("--conditions", nargs="+", default=list(common.CONDITIONS), choices=common.CONDITIONS)
    ap.add_argument("--models", nargs="+", default=["baseline", "finetuned"], choices=list(MODEL_DIRS))
    ap.add_argument("--ids", nargs="+", default=None, help="subset id kalimat")
    ap.add_argument("--limit", type=int, default=None, help="maks kalimat per pembicara")
    ap.add_argument("--cpu-threads", type=int, default=4)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--out-name", default="offline_asr.csv")
    args = ap.parse_args()

    results_dir = Path(args.results_dir) if args.results_dir else common.RESULTS / (args.tag or "default")
    speakers = args.speakers or common.list_speakers()
    sentences = common.load_sentences()
    if args.ids:
        sentences = [s for s in sentences if s["id"] in set(args.ids)]

    # Kumpulkan item yang filenya ada, per pembicara (limit per pembicara pada kalimat yang ada di clean).
    items = []
    for spk in speakers:
        sel = [s for s in sentences if common.audio_path("clean", spk, s["id"]).is_file()]
        if args.limit:
            sel = sel[: args.limit]
        for s in sel:
            for cond in args.conditions:
                p = common.audio_path(cond, spk, s["id"])
                if not p.is_file():
                    print(f"PERINGATAN: tidak ada {p}", file=sys.stderr)
                    continue
                items.append((spk, s, cond, p))
    if not items:
        print("Tidak ada audio ditemukan.", file=sys.stderr)
        return 1

    log = common.progress_logger("eval_offline")
    total = len(items) * len(args.models)
    print(f"PID-log: {log.path}; {len(items)} audio x {len(args.models)} model = {total}")

    import ctranslate2
    from faster_whisper import WhisperModel

    if "int8" not in ctranslate2.get_supported_compute_types("cpu"):
        raise RuntimeError("CPU runtime ini tidak mendukung CT2 int8.")
    normalizer = common.get_whisper_normalizer()

    rows, warmups, shas = [], {}, {}
    done = 0
    for mname in args.models:
        mdir = MODEL_DIRS[mname]
        shas[mname] = model_sha(mdir)
        model = WhisperModel(str(mdir), device="cpu", compute_type="int8",
                             cpu_threads=args.cpu_threads, num_workers=1, local_files_only=True)
        try:
            spk0, s0, cond0, p0 = items[0]
            w0, _ = common.read_wav_float(p0)
            _t, _s, wt = transcribe_one(model, w0)
            warmups[mname] = {"speaker": spk0, "id": s0["id"], "condition": cond0, "seconds": wt}
            for spk, s, cond, p in items:
                wave, sr = common.read_wav_float(p)
                if sr != common.SAMPLE_RATE:
                    raise ValueError(f"{p}: sample rate {sr} != {common.SAMPLE_RATE}")
                dur = len(wave) / sr
                text, segs, el = transcribe_one(model, wave)
                ref = s["reference_text"]
                rows.append({
                    "speaker": spk, "id": s["id"], "intent": s["intent"], "group": s["group"],
                    "condition": cond, "model": mname,
                    "hyp_raw": text, "hyp_norm": normalizer(text).strip(),
                    "ref_norm": normalizer(ref).strip(), "reference_text": ref,
                    "audio_path": p.resolve().relative_to(common.ROOT).as_posix(),
                    "audio_duration_s": round(dur, 6), "inference_s": round(el, 6),
                    "rtf": round(el / dur, 6) if dur > 0 else "",
                    "n_segments": len(segs),
                    "avg_logprob_mean": round(sum(g.avg_logprob for g in segs) / len(segs), 6) if segs else "",
                    "no_speech_prob_max": round(max(g.no_speech_prob for g in segs), 6) if segs else "",
                    "compression_ratio_max": round(max(g.compression_ratio for g in segs), 6) if segs else "",
                })
                done += 1
                log(done, total, f"{mname} {cond} {spk}/{s['id']}")
        finally:
            del model
            gc.collect()

    meta = {
        "script": "eval_cs/eval_offline.py",
        "decode_kwargs": DECODE_KWARGS,
        "decode_reference": "asr_kaggle/k3_ct2_eval/asr-whisper-k3-ct2-eval.ipynb ct2_predictions (== _vendor/nb02_c8.py.txt:168-183)",
        "text_join": "' '.join(s.text.strip() for s in segments).strip()",
        "compute_type": "int8", "device": "cpu", "num_workers": 1,
        "model_dirs": {k: str(MODEL_DIRS[k]) for k in args.models},
        "model_hashes": shas, "warmup": warmups,
        "venv_python": sys.executable,
        "speakers": speakers, "conditions": args.conditions, "models": args.models,
        "ids": args.ids, "limit": args.limit,
    }
    out = results_dir / args.out_name
    common.write_results(rows, out, meta=meta, cpu_threads=args.cpu_threads)
    print(f"Tulis {len(rows)} baris -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
