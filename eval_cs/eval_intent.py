"""Klasifikasi intent RoBERTa (CPU, batch 1) atas reference_text dan hipotesis ASR.

Model: artifacts/roberta-base-gpu/seed_42/model (local_files_only). Input model = common.text_norm(teks mentah)
(reference_text atau hyp_raw; BUKAN hasil normalizer Whisper). Tokenisasi: truncation=True, max_length=24
(sama dengan MAX_LENGTH di kaggle_kernel/build_training_notebook.py). Teks kosong setelah text_norm tetap
diklasifikasi (hanya token spesial) dan ditandai empty_input=True.
Latensi per kalimat = perf_counter sekitar tokenisasi + forward + softmax; warm-up 3 forward pada input pertama
(dikeluarkan). Jalan di .venv-eval; tidak mengimpor whisper_live.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common

MAX_LENGTH = 24
WARMUP_PASSES = 3
LEGACY_PRESET = "legacy_native_commit"  # sama dengan summarize.py: streaming tanpa kolom/nilai preset


def asr_preset(mode: str, row: dict) -> str:
    """Preset untuk satu baris ASR: offline '-'; streaming dari kolom preset (kosong/tanpa kolom -> legacy)."""
    if mode != "streaming":
        return "-"
    p = (row.get("preset") or "").strip()
    return p if p else LEGACY_PRESET


def asr_run_dataset(mode: str, row: dict, offline_dataset: str = "dev") -> tuple[str, str]:
    """(run_index, dataset): offline '-' / dataset dari kolom bila ada, jika tidak offline_dataset; streaming
    run_index default 1 dan dataset default dev bila CSV lama tanpa kolom (semua hasil lama = spk01 = DEV)."""
    ds = (row.get("dataset") or "").strip()
    if mode != "streaming":
        return "-", ds or offline_dataset
    return (row.get("run_index") or "").strip() or "1", ds or "dev"


def read_csv(path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--asr", action="append", default=[], metavar="MODE=PATH",
                    help="hipotesis ASR, mis. offline=offline_asr.csv atau streaming=streaming_asr.csv (boleh berulang)")
    ap.add_argument("--no-reference", action="store_true", help="lewati mode reference")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--limit", type=int, default=None, help="maks baris per sumber (smoke)")
    ap.add_argument("--offline-dataset", choices=["dev", "test"], default=None,
                    help="label dataset untuk baris ASR offline tanpa kolom dataset (default dev). Bila CSV punya kolom "
                         "dataset yang bertentangan dengan flag ini -> error")
    ap.add_argument("--out-name", default="intent_predictions.csv")
    args = ap.parse_args()

    asr_inputs = []
    for spec in args.asr:
        if "=" not in spec:
            ap.error(f"--asr harus MODE=PATH, dapat {spec!r}")
        mode, path = spec.split("=", 1)
        if mode not in ("offline", "streaming"):
            ap.error(f"mode harus offline/streaming, dapat {mode!r}")
        if not Path(path).is_file():
            ap.error(f"file tidak ada: {path}")
        asr_inputs.append((mode, Path(path)))

    offline_dataset = args.offline_dataset or "dev"

    # Susun item: (source_mode, speaker, id, intent, group, condition, model, raw_text, preset)
    items, input_files = [], {}
    if not args.no_reference:
        input_files["sentences.csv"] = {"path": str(common.SENTENCES_CSV),
                                        "sha256": common.sha256_file(common.SENTENCES_CSV)}
        rows = common.load_sentences()
        if args.limit:
            rows = rows[: args.limit]
        for r in rows:
            items.append(("reference", "-", r["id"], r["intent"], r["group"], "-", "-", r["reference_text"], "-", "-", "-"))
    for mode, path in asr_inputs:
        # Satu list per mode: setiap --asr dicatat (path + sha256), tidak ada yang tertimpa.
        input_files.setdefault(f"asr:{mode}", []).append(
            {"path": str(path), "sha256": common.sha256_file(path)})
        rows = read_csv(path)
        if args.limit:
            rows = rows[: args.limit]
        if mode == "offline" and args.offline_dataset:
            bad = sorted({(r.get("dataset") or "").strip() for r in rows}
                         - {"", args.offline_dataset})
            if bad:
                print(f"ERROR: {path} punya kolom dataset {bad} yang bertentangan dengan "
                      f"--offline-dataset {args.offline_dataset}", file=sys.stderr)
                return 2
        for r in rows:
            items.append((mode, r["speaker"], r["id"], r["intent"], r["group"],
                          r["condition"], r["model"], r["hyp_raw"], asr_preset(mode, r),
                          *asr_run_dataset(mode, r, offline_dataset)))
    if not items:
        print("Tidak ada input.", file=sys.stderr)
        return 1

    results_dir = Path(args.results_dir) if args.results_dir else common.RESULTS / "default"
    log = common.progress_logger("eval_intent")
    total = len(items)
    print(f"PID-log: {log.path}; {total} input")

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(args.threads)
    tok = AutoTokenizer.from_pretrained(str(common.ROBERTA_DIR), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(str(common.ROBERTA_DIR), local_files_only=True)
    model.eval()
    model.to("cpu")

    with open(common.LABEL_MAPPING, encoding="utf-8") as f:
        lm = json.load(f)
    id2label = {int(k): v for k, v in lm["id2label"].items()}
    cfg_id2label = {int(k): v for k, v in model.config.id2label.items()}
    assert id2label == cfg_id2label, "label_mapping.json tidak sama dengan config.id2label"
    assert {v: k for k, v in id2label.items()} == lm["label2id"], "label2id tidak konsisten dengan id2label"

    def classify(text_n: str):
        t0 = time.perf_counter()
        enc = tok(text_n, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
        t1 = time.perf_counter()
        logits = model(**enc).logits
        probs = torch.softmax(logits, dim=-1)[0]
        t2 = time.perf_counter()
        return enc, probs, (t1 - t0) * 1000, (t2 - t1) * 1000, (t2 - t0) * 1000

    first_norm = common.text_norm(items[0][7])
    with torch.inference_mode():
        for _ in range(WARMUP_PASSES):
            classify(first_norm)

        out = []
        for i, (mode, spk, sid, intent, group, cond, mname, raw, preset, run_index, dataset) in enumerate(items, 1):
            tn = common.text_norm(raw)
            enc, probs, tok_ms, fwd_ms, tot_ms = classify(tn)
            top = torch.topk(probs, 2)
            i1, i2 = int(top.indices[0]), int(top.indices[1])
            pred = id2label[i1]
            out.append({
                "source_mode": mode, "speaker": spk, "id": sid, "intent": intent, "group": group,
                "condition": cond, "model": mname, "preset": preset,
                "run_index": run_index, "dataset": dataset,
                "text_input": raw, "text_norm": tn,
                "empty_input": tn == "", "pred_intent": pred,
                "confidence": round(float(top.values[0]), 6),
                "top2_intent": id2label[i2], "top2_conf": round(float(top.values[1]), 6),
                "correct": pred == intent, "n_tokens": int(enc["input_ids"].shape[1]),
                "tokenize_ms": round(tok_ms, 4), "forward_ms": round(fwd_ms, 4),
                "total_ms": round(tot_ms, 4),
            })
            log(i, total, f"{mode} {spk}/{sid}")

    meta = {
        "script": "eval_cs/eval_intent.py",
        "model_dir": str(common.ROBERTA_DIR),
        "model_safetensors_sha256": common.sha256_file(common.ROBERTA_DIR / "model.safetensors"),
        "label_mapping": str(common.LABEL_MAPPING),
        "n_labels": len(id2label),
        "max_length": MAX_LENGTH, "truncation": True,
        "input_text": "common.text_norm(raw text) (reference_text atau hyp_raw)",
        "run_index_dataset_policy": "reference '-'; offline run_index '-' dan dataset dari kolom (kosong -> dev); "
                                    "streaming run_index/dataset dari kolom ASR (kosong/tanpa kolom -> 1 / dev)",
        "preset_policy": "reference/offline '-'; streaming = kolom preset baris ASR (kosong/tanpa kolom -> legacy_native_commit)",
        "empty_input_policy": "tetap diklasifikasi (hanya token spesial), empty_input=True",
        "batch_size": 1, "warmup_passes": WARMUP_PASSES, "device": "cpu",
        "latency_definition": "perf_counter: tokenize_ms; forward_ms (forward+softmax); total_ms = keduanya",
        "input_files": input_files,
        "n_empty_input": sum(1 for r in out if r["empty_input"]),
        "venv_python": sys.executable, "limit": args.limit,
        "offline_dataset": offline_dataset, "offline_dataset_explicit": args.offline_dataset is not None,
    }
    path = results_dir / args.out_name
    common.write_results(out, path, meta=meta, cpu_threads=args.threads)
    print(f"Tulis {len(out)} baris -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
