"""Tabel analisis ambang confidence untuk aplikasi, HANYA dari hasil DEV spk01 (tanpa data TEST).

    eval_cs/.venv-eval/Scripts/python.exe -m app.threshold_table [--out app/functest_results/tahapB/threshold_dev.md]

Sumber: eval_cs/results/dev_spk01/summary/intent_threshold.csv (coverage/akurasi per ambang 0,3-0,9) dan
eval_cs/results/dev_spk01/intent_predictions.csv (untuk merinci giliran yang ditolak: benar vs salah).
Kedua file adalah hasil evaluasi lokal dan tidak dipublikasikan.
Baris: streaming, preset guard_ngram (konfigurasi terkunci), run 1, clean, kedua model. Aturan dijawab sama dengan
summarize.intent_threshold: confidence >= ambang. Tabel dihitung ulang dari prediksi dan dicocokkan dengan CSV ringkasan.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "eval_cs" / "results" / "dev_spk01"
THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    pred = pd.read_csv(DEV / "intent_predictions.csv")
    summ = pd.read_csv(DEV / "summary" / "intent_threshold.csv")
    sub = pred[(pred.source_mode == "streaming") & (pred.preset == "guard_ngram") & (pred.condition == "clean")
               & (pred.run_index.astype(str) == "1")]
    if set(sub.dataset.astype(str)) != {"dev"}:
        print(f"ERROR: dataset bukan hanya dev: {set(sub.dataset)}", file=sys.stderr)
        return 2
    lines = ["# Analisis ambang confidence (DEV spk01, streaming guard_ngram, clean, run 1)", "",
             (f"Sumber: `{(DEV / 'intent_predictions.csv').relative_to(ROOT).as_posix()}` dan "
             f"`{(DEV / 'summary' / 'intent_threshold.csv').relative_to(ROOT).as_posix()}`. "
             "Dijawab = confidence >= ambang. Uji fungsi aplikasi tidak memakai data TEST."), "",
             ("| model | ambang | n | dijawab | coverage | benar dari dijawab | akurasi dijawab | salah dijawab "
             "| ditolak (benar / salah) |"),
             "|---|---|---|---|---|---|---|---|---|"]
    for model, g in sub.groupby("model", sort=True):
        for t in THRESHOLDS:
            ans = g[g.confidence >= t - 1e-9]
            rej = g[g.confidence < t - 1e-9]
            nc = int(ans.correct.sum())
            s = summ[(summ.source_mode == "streaming") & (summ.preset == "guard_ngram") & (summ.model == model)
                     & (summ.run_index.astype(str) == "1") & ((summ.threshold - t).abs() < 1e-9)]
            assert len(s) == 1 and int(s.n_answered.iloc[0]) == len(ans) and int(s.n_correct_answered.iloc[0]) == nc, \
                f"tidak cocok dengan intent_threshold.csv: {model} {t}"
            rc, rw = int(rej.correct.sum()), int((~rej.correct.astype(bool)).sum())
            lines.append(f"| {model} | {t:.1f} | {len(g)} | {len(ans)} | {len(ans) / len(g):.3f} | {nc} | "
                         f"{nc / len(ans):.3f} | {len(ans) - nc} | {len(rej)} ({rc} / {rw}) |")
    lines += ["", "Giliran dengan confidence < 0,9 (id, intent benar, prediksi, confidence, benar?):", ""]
    for model, g in sub.groupby("model", sort=True):
        low = g[g.confidence < 0.9].sort_values("confidence")
        items = [f"{r.id} {r.intent}->{r.pred_intent} {r.confidence:.3f} {'benar' if r.correct else 'SALAH'}"
                 for r in low.itertuples()]
        lines.append(f"- {model}: " + "; ".join(items))
    wrong_hi = sub[(~sub.correct.astype(bool)) & (sub.confidence >= 0.9)]
    lines.append("- salah dengan confidence >= 0,9 (tidak tertolak ambang mana pun di tabel): " + "; ".join(
        f"{r.model} {r.id} {r.intent}->{r.pred_intent} {r.confidence:.3f}" for r in wrong_hi.itertuples()))
    # Kepekaan terhadap noise (masih DEV): ASR offline clean/snr10/snr5 (intent_threshold.csv hanya memuat clean).
    off = pred[(pred.source_mode == "offline") & (pred.dataset.astype(str) == "dev")]
    lines += ["", ("Kepekaan terhadap noise (DEV, ASR offline; bukan konfigurasi aplikasi, hanya indikasi): "
              "dijawab / salah dijawab per ambang"), "",
              "| model | kondisi | n | " + " | ".join(f"{t:.1f}" for t in THRESHOLDS) + " |",
              "|---|---|---|" + "---|" * len(THRESHOLDS)]
    for (model, cond), g in off.groupby(["model", "condition"], sort=True):
        cells = []
        for t in THRESHOLDS:
            ans = g[g.confidence >= t - 1e-9]
            cells.append(f"{len(ans)} / {len(ans) - int(ans.correct.sum())}")
        lines.append(f"| {model} | {cond} | {len(g)} | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
