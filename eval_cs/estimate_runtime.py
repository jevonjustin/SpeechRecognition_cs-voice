"""Estimasi waktu run penuh eval_cs dari hasil uji pipeline (tanpa menjalankan model).

Masukan: offline_asr.csv dan streaming_asr.csv (kolom wall_s) dari satu folder hasil uji, plus waktu dinding tiap
tahap yang diukur runner (argumen CLI, detik). Semua angka keluaran = fungsi dari masukan itu.

Model biaya (asumsi, dicatat di meta):
- offline: stage_s / jumlah baris offline_asr.csv per baris (termasuk muat model + warm-up uji, jadi sedikit
  berlebih bila diskala) x jumlah baris run penuh (N x 54 x kondisi x 2 model; selalu 3 kondisi, 2 model).
- intent: stage_s / jumlah baris intent_predictions.csv x (baris offline + baris streaming opsi + baris referensi).
- noisy: stage_s / jumlah berkas noisy_mix.csv x (N x 54 x 2 SNR).
- streaming: rata-rata kolom waktu (--streaming-time-col wall_s | wall_until_final_s) per utterance PER
  (model, preset) (semua kondisi dan id uji) x jumlah utterance opsi + n_server_start x overhead, overhead =
  (stage_s - jumlah wall_s) / n_server_start uji (default = jumlah pasangan (model, preset) di CSV). Overhead
  selalu dari wall_s (waktu dinding yang benar-benar terukur), apa pun kolom pilihan. wall_until_final_s
  mengabaikan tunggu komit native (native_wait_s > 0): estimasi run "mirip aplikasi" tanpa tunggu itu.
  CSV streaming lama tanpa kolom preset -> preset "legacy_native_commit".
  Baris opsi dihitung per preset (satu preset dijalankan per run, offline/intent/noisy dihitung sekali per
  baris) dan satu baris "all_presets" (semua preset dijalankan; offline/noisy sekali).
  Rata-rata per model dari subset id mencampur kalimat contains_number; bias ini tidak dikoreksi.
- test_full (aktif bila --preset-finetuned DAN --preset-baseline diberikan): offline semua kondisi x 2 model +
  streaming semua kondisi x 2 model, satu preset per model; waktu per utterance streaming = rata-rata per (model,
  preset) dari CSV streaming (CATATAN: pada uji dev streaming hanya diukur pada kondisi clean; kondisi noisy
  diasumsikan sama, padahal fallback/loop halusinasi bisa lebih sering pada noisy -> estimasi bisa terlalu rendah).
  Keluaran juga per sesi per model (satu sesi = offline + streaming satu model; intent dan noisy tidak dihitung
  dalam sesi model) agar pembagian sesi bisa diusulkan.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common

N_SENT = 54
MODELS = ("finetuned", "baseline")
LEGACY = "legacy_native_commit"


def read_rows(path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def options(n_spk: int, n_sub: int) -> dict:
    """option -> (deskripsi, {model: jumlah utterance streaming}, jumlah server start)."""
    s = n_spk * N_SENT
    sub = n_spk * n_sub
    return {
        "A": ("clean+snr10+snr5 x 2 model x 54", {m: 3 * s for m in MODELS}, 2),
        "B": ("clean+snr10 x 2 model x 54", {m: 2 * s for m in MODELS}, 2),
        "C": ("clean x 2 model x 54", {m: s for m in MODELS}, 2),
        "D": ("clean x finetuned saja x 54", {"finetuned": s, "baseline": 0}, 1),
        "E": ("clean x 2 model x 54 + snr10/snr5 x 2 model pada subset", {m: s + 2 * sub for m in MODELS}, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results-dir", default=str(common.RESULTS / "pipeline_test_spk01"))
    ap.add_argument("--streaming-csv", help="default <results-dir>/streaming_asr.csv")
    ap.add_argument("--offline-csv", help="default <results-dir>/offline_asr.csv")
    ap.add_argument("--intent-csv", help="default <results-dir>/intent_predictions.csv")
    ap.add_argument("--noisy-csv", help="default <results-dir>/noisy_mix.csv")
    ap.add_argument("--out-dir", help="folder keluaran (default = results-dir)")
    ap.add_argument("--offline-stage-s", type=float, required=True)
    ap.add_argument("--streaming-stage-s", type=float, required=True)
    ap.add_argument("--intent-stage-s", type=float, required=True)
    ap.add_argument("--noisy-stage-s", type=float, required=True)
    ap.add_argument("--streaming-time-col", choices=("wall_s", "wall_until_final_s"), default="wall_s",
                    help="kolom waktu per utterance untuk estimasi streaming (wall_until_final_s = tanpa tunggu "
                         "komit native)")
    ap.add_argument("--speakers", type=int, default=5, help="jumlah pembicara run penuh (mis. 4 untuk spk02-05)")
    ap.add_argument("--preset-finetuned", help="preset streaming model finetuned untuk opsi test_full")
    ap.add_argument("--preset-baseline", help="preset streaming model baseline untuk opsi test_full")
    ap.add_argument("--test-server-starts", type=int,
                    help="jumlah start server pada run uji (default = jumlah pasangan model x preset di CSV)")
    ap.add_argument("--limit-hours", type=float, default=3.0)
    ap.add_argument("--out-name", default="runtime_estimate")
    args = ap.parse_args()

    d = Path(args.results_dir)
    off = read_rows(args.offline_csv or d / "offline_asr.csv")
    stm = read_rows(args.streaming_csv or d / "streaming_asr.csv")
    n_int = len(read_rows(args.intent_csv or d / "intent_predictions.csv"))
    n_noisy = len(read_rows(args.noisy_csv or d / "noisy_mix.csv"))
    out_dir = Path(args.out_dir) if args.out_dir else d
    tcol = args.streaming_time_col

    for r in stm:
        r["preset"] = (r.get("preset") or "").strip() or LEGACY
    for col in {"wall_s", tcol}:
        miss = [r for r in stm if (r.get(col) or "").strip() == ""]
        if miss:
            raise SystemExit(f"kolom {col} kosong/tidak ada pada {len(miss)} baris streaming")
    presets = sorted({r["preset"] for r in stm})
    pairs = sorted({(r["model"], r["preset"]) for r in stm})
    n_starts_test = args.test_server_starts or len(pairs)
    n_sub = len({r["id"] for r in stm})
    vals = defaultdict(list)
    for r in stm:
        vals[(r["model"], r["preset"])].append(float(r[tcol]))
    mean_t = {k: sum(v) / len(v) for k, v in vals.items()}
    sum_wall = sum(float(r["wall_s"]) for r in stm)
    overhead = (args.streaming_stage_s - sum_wall) / n_starts_test
    native_waits = defaultdict(set)
    for r in stm:
        native_waits[r["preset"]].add(r.get("native_wait_s", "") or "n/a")

    per_off = args.offline_stage_s / len(off)
    per_int = args.intent_stage_s / n_int
    per_noisy = args.noisy_stage_s / n_noisy
    N = args.speakers
    off_s = per_off * N * N_SENT * 3 * len(MODELS)
    noisy_s = per_noisy * N * N_SENT * 2
    ref_rows = N * N_SENT

    rows = []
    for key, (desc, per_model, starts_per_model) in options(N, n_sub).items():
        active = [m for m, n in per_model.items() if n > 0]
        missing = [(m, p) for p in presets for m in active if (m, p) not in mean_t]
        if missing:
            raise SystemExit(f"opsi {key}: tidak ada data uji untuk (model, preset) {missing}")
        parts = {}
        for p in presets:
            n_stream = sum(per_model.values())
            starts = len(active)
            stream_s = sum(mean_t[(m, p)] * per_model[m] for m in active) + starts * overhead
            parts[p] = (n_stream, starts, stream_s)
        scopes = {p: [p] for p in presets}
        scopes["all_presets"] = presets
        for label, ps in scopes.items():
            n_stream = sum(parts[p][0] for p in ps)
            starts = sum(parts[p][1] for p in ps)
            stream_s = sum(parts[p][2] for p in ps)
            intent_s = per_int * (N * N_SENT * 3 * len(MODELS) + n_stream + ref_rows)
            total = off_s + intent_s + noisy_s + stream_s
            rows.append({
                "option": key, "preset": label, "description": desc, "n_speakers": N,
                "streaming_time_col": tcol, "n_streaming_utts": n_stream,
                "n_server_starts": starts, "noisy_s": round(noisy_s, 1), "offline_s": round(off_s, 1),
                "streaming_s": round(stream_s, 1), "intent_s": round(intent_s, 1), "total_s": round(total, 1),
                "noisy_h": round(noisy_s / 3600, 3), "offline_h": round(off_s / 3600, 3),
                "streaming_h": round(stream_s / 3600, 3), "intent_h": round(intent_s / 3600, 3),
                "total_h": round(total / 3600, 3), "exceeds_limit": total / 3600 > args.limit_hours,
            })

    tf_sessions = []
    if bool(args.preset_finetuned) != bool(args.preset_baseline):
        raise SystemExit("test_full butuh --preset-finetuned DAN --preset-baseline")
    if args.preset_finetuned:
        chosen = {"finetuned": args.preset_finetuned, "baseline": args.preset_baseline}
        miss = [(m, p) for m, p in chosen.items() if (m, p) not in mean_t]
        if miss:
            raise SystemExit(f"test_full: tidak ada data streaming uji untuk (model, preset) {miss}; "
                             f"tersedia: {sorted(mean_t)}")
        n_utt_model = N * N_SENT * 3  # semua kondisi (3) x 54 id x N pembicara, per model
        for m, p in chosen.items():
            off_m = per_off * n_utt_model
            str_m = mean_t[(m, p)] * n_utt_model + overhead  # satu server start per model
            tf_sessions.append({"model": m, "preset": p, "n_speakers": N, "n_offline_utts": n_utt_model,
                                "n_streaming_utts": n_utt_model, "mean_stream_s_per_utt": mean_t[(m, p)],
                                "offline_s": round(off_m, 1), "streaming_s": round(str_m, 1),
                                "session_s": round(off_m + str_m, 1), "offline_h": round(off_m / 3600, 3),
                                "streaming_h": round(str_m / 3600, 3),
                                "session_h": round((off_m + str_m) / 3600, 3),
                                "exceeds_limit": (off_m + str_m) / 3600 > args.limit_hours})
        n_stream = 2 * n_utt_model
        stream_s = sum(x["streaming_s"] for x in tf_sessions)
        intent_s = per_int * (N * N_SENT * 3 * len(MODELS) + n_stream + ref_rows)
        total = off_s + intent_s + noisy_s + stream_s
        rows.append({
            "option": "test_full", "preset": "|".join(f"{m}={p}" for m, p in chosen.items()),
            "description": "offline semua kondisi x 2 model + streaming semua kondisi x 2 model (preset per model)",
            "n_speakers": N, "streaming_time_col": tcol, "n_streaming_utts": n_stream, "n_server_starts": 2,
            "noisy_s": round(noisy_s, 1), "offline_s": round(off_s, 1), "streaming_s": round(stream_s, 1),
            "intent_s": round(intent_s, 1), "total_s": round(total, 1), "noisy_h": round(noisy_s / 3600, 3),
            "offline_h": round(off_s / 3600, 3), "streaming_h": round(stream_s / 3600, 3),
            "intent_h": round(intent_s / 3600, 3), "total_h": round(total / 3600, 3),
            "exceeds_limit": total / 3600 > args.limit_hours})

    basis = {
        "results_dir": str(d), "n_offline_rows_test": len(off), "n_streaming_rows_test": len(stm),
        "n_intent_rows_test": n_int, "n_noisy_files_test": n_noisy, "n_subset_ids_test": n_sub,
        "stage_s": {"offline": args.offline_stage_s, "streaming": args.streaming_stage_s,
                    "intent": args.intent_stage_s, "noisy": args.noisy_stage_s},
        "streaming_time_col": tcol, "presets": presets,
        "streaming_native_wait_s_in_test": {p: sorted(v) for p, v in native_waits.items()},
        "streaming_mean_time_s_per_utt": {f"{m}|{p}": v for (m, p), v in sorted(mean_t.items())},
        "streaming_sum_wall_s_test": sum_wall,
        "server_start_overhead_s": overhead, "test_server_starts": n_starts_test,
        "per_row_s": {"offline": per_off, "intent": per_int, "noisy_file": per_noisy},
        "limit_hours": args.limit_hours, "speakers": N,
        "test_full_sessions": tf_sessions,
        "test_full_caveat": "waktu streaming per utterance diukur pada kondisi clean saja (dev); noisy belum diukur",
        "assumptions": ["offline skala per baris termasuk muat model/warm-up uji (sedikit berlebih)",
                        f"rata-rata {tcol} per (model, preset) dari subset uji dipakai untuk semua id/kondisi",
                        "overhead server start dihitung dari wall_s walau kolom pilihan wall_until_final_s",
                        "offline selalu 3 kondisi x 2 model x 54 di semua opsi; intent per baris konstan",
                        "baris per preset = satu preset saja; all_presets = semua preset (offline/noisy sekali)",
                        "test_full: waktu streaming/utt dari CSV uji (clean saja) dipakai untuk semua kondisi; 1 server start/model",
                        "tidak ada overhead pemuatan/jeda antar sesi di luar server start"],
    }
    out = out_dir / f"{args.out_name}.csv"
    common.write_results(rows, out, meta=basis, cpu_threads="n/a (estimate_runtime: no inference)")
    if tf_sessions:
        common.write_results(tf_sessions, out_dir / f"{args.out_name}_test_full_sessions.csv", meta=basis,
                             cpu_threads="n/a (estimate_runtime: no inference)")
    with open(out_dir / f"{args.out_name}.json", "w", encoding="utf-8") as f:
        json.dump({"basis": basis, "options": rows}, f, indent=2, ensure_ascii=False)

    print(f"Dasar ({tcol}): mean/utt {basis['streaming_mean_time_s_per_utt']}; overhead per server start "
          f"{overhead:.1f} s; offline {per_off:.4f} s/baris; intent {per_int:.4f} s/baris")
    print(f"{'opsi':<10}{'preset':<22}{'n_stream':>9}{'noisy_h':>9}{'offline_h':>10}{'stream_h':>9}"
          f"{'intent_h':>9}{'total_h':>9}  >lim")
    for r in rows:
        print(f"{r['option']:<10}{r['preset']:<22}{r['n_streaming_utts']:>9}{r['noisy_h']:>9.3f}"
              f"{r['offline_h']:>10.3f}{r['streaming_h']:>9.3f}{r['intent_h']:>9.3f}{r['total_h']:>9.3f}"
              f"  {r['exceeds_limit']}")
    for k, (desc, _, _) in options(N, n_sub).items():
        print(f"  {k}: {desc}")
    if tf_sessions:
        print("test_full per sesi model (offline + streaming; intent dan noisy di luar sesi):")
        for x in tf_sessions:
            print(f"  {x['model']:<10}{x['preset']:<22}offline {x['offline_h']:.3f} h + streaming "
                  f"{x['streaming_h']:.3f} h = sesi {x['session_h']:.3f} h  >lim {x['exceeds_limit']}")
        print("  CATATAN: waktu streaming diukur pada kondisi clean saja; noisy diasumsikan sama.")
    print(f"Tulis {out} dan {out.with_suffix('.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
