"""Build kaggle_kernel/speech-recognition.ipynb (fine-tune roberta-base, multi-seed, GPU-only) from readable source."""

from pathlib import Path

import nbformat as nbf

CELLS = []


def md(text):
    CELLS.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    CELLS.append(nbf.v4.new_code_cell(text.strip()))


# ---------------------------------------------------------------- cell 1: env
code("""
import json
import os
import platform
import sys
import time

import torch
import transformers

T0 = time.perf_counter()  # wall-clock of the whole notebook starts here
WORK_DIR = "/kaggle/working"
os.makedirs(WORK_DIR, exist_ok=True)

CUDA = torch.cuda.is_available()
assert CUDA, (
    "torch.cuda.is_available() == False: notebook ini wajib jalan di GPU "
    "(accelerator NvidiaTeslaT4). Berhenti agar tidak diam-diam training di CPU. "
    "Push ulang dengan: kaggle kernels push -p kaggle_kernel --accelerator NvidiaTeslaT4"
)
ENV = {
    "python": sys.version,
    "platform": platform.platform(),
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "torch_version_cuda": torch.version.cuda,
    "cuda_available": CUDA,
    "cuda_device_count": torch.cuda.device_count(),
    "gpu_names": [
        torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
    ],
    "cpu_count": os.cpu_count(),
}
for k, v in ENV.items():
    print(f"{k}: {v}")
with open(os.path.join(WORK_DIR, "env.json"), "w", encoding="utf-8") as f:
    json.dump(ENV, f, indent=2)
""")

md("""
# Fine-tuning RoBERTa-base untuk klasifikasi intent (Bitext Customer Support)

Input model: kolom `text_norm` dari split hasil dedup (`train.csv`, `val.csv`,
`test.csv`). Label: 27 intent. Training memakai Hugging Face `Trainer`.
Placeholder (mis. `{{Order Number}}`) dipakai apa adanya di `text_norm`.

Catatan:
- Hyperparameter di bawah adalah **nilai awal (starting values), bukan klaim
  optimal**; tidak ada tuning di sini.
- `MAX_LENGTH` = 24, berbasis data (lihat `REPORT_dedup_split.md`): kelipatan 8
  terkecil >= token maksimum (dengan special tokens) `text_norm` deduped; sel
  konfigurasi gagal bila bukan int.
- Warmup dihitung eksplisit sebagai `warmup_steps = ceil(0.06 * total_steps)`
  (bukan rasio otomatis); rumus ada di sel Model dan Trainer.
- Argumen `eval_strategy` dipakai tanpa fallback; argumen yang ditolak
  `TrainingArguments` menyebabkan error eksplisit, tidak dibuang diam-diam.
- Checkpoint Trainer disimpan di luar `/kaggle/working` (`/tmp/checkpoints`);
  model terbaik disimpan ke `/kaggle/working/model`.
- Test dievaluasi satu kali per seed, setelah model terbaik (berdasar macro-F1
  val) dimuat.
- Multi-seed: `SEEDS` (default 42, 43, 44) dijalankan berurutan dengan
  konfigurasi, data, dan split yang sama; hanya seed training yang berbeda.
  Output tiap seed di `/kaggle/working/seed_<seed>/`. Model yang dipakai
  aplikasi adalah seed 42 (`APP_SEED`); hanya model seed itu yang disimpan
  (`seed_42/model`). Seed lain hanya untuk mean dan std metrik test
  (`seed_summary.json`). Untuk menjalankan satu seed saja: `SEEDS = [42]`.
- Latency tidak diukur di notebook ini (diukur di laptop pengguna).
""")

md("## Konfigurasi")
code("""
CONFIG = {
    "MODEL_NAME": "roberta-base",
    "SEED": 42,  # APP_SEED: model aplikasi
    "learning_rate": 2e-5,
    "per_device_train_batch_size": 32,
    "per_device_eval_batch_size": 64,
    "gradient_accumulation_steps": 1,
    "num_train_epochs": 4,
    "weight_decay": 0.01,
    "warmup_fraction": 0.06,
    "eval_save_strategy": "epoch",
    "logging_strategy": "epoch",
    "load_best_model_at_end": True,
    "metric_for_best_model": "macro_f1",
    "save_total_limit": 2,
    "report_to": "none",
    "checkpoint_dir": "/tmp/checkpoints",
}
# Data-driven (REPORT_dedup_split.md): smallest multiple of 8 >= max token length
# (with special tokens) of text_norm across all deduped rows; max measured = 21
# (tokens.recommended_max_length_text_norm in results.json). Model input is text_norm.
MAX_LENGTH = 24
assert isinstance(MAX_LENGTH, int), "MAX_LENGTH harus int (isi dari REPORT_dedup_split.md)"
CONFIG["MAX_LENGTH"] = MAX_LENGTH

# Multi-seed option: set SEEDS = [42] to run only the app model.
SEEDS = [42, 43, 44]
APP_SEED = CONFIG["SEED"]
assert APP_SEED in SEEDS, "APP_SEED (42) harus termasuk SEEDS"
assert len(set(SEEDS)) == len(SEEDS)
CONFIG["SEEDS"] = SEEDS
print(CONFIG)
""")

md("## Environment dan data")
code("""
import inspect
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

WORK = Path(WORK_DIR)


def find(name):
    hits = sorted(Path("/kaggle/input").rglob(name))
    assert hits, f"{name} tidak ditemukan di /kaggle/input"
    assert len(hits) == 1, (
        f"{name}: ditemukan {len(hits)} kandidat di /kaggle/input, harus tepat 1: "
        + ", ".join(str(h) for h in hits)
    )
    print("resolved", name, "->", hits[0])
    return hits[0]


train_df = pd.read_csv(find("train.csv"), keep_default_na=False)
val_df = pd.read_csv(find("val.csv"), keep_default_na=False)
test_df = pd.read_csv(find("test.csv"), keep_default_na=False)
print({"train": len(train_df), "val": len(val_df), "test": len(test_df)})
assert len(train_df) == 19187, f"len(train)={len(train_df)}, diharapkan 19187"
assert len(val_df) == 2398, f"len(val)={len(val_df)}, diharapkan 2398"
assert len(test_df) == 2399, f"len(test)={len(test_df)}, diharapkan 2399"

labels = sorted(train_df["intent"].unique())
label2id = {l: i for i, l in enumerate(labels)}
id2label = {i: l for l, i in label2id.items()}
assert len(labels) == 27, f"jumlah label={len(labels)}, diharapkan 27"
assert set(val_df["intent"]) <= set(labels), "val punya label yang tidak ada di train"
assert set(test_df["intent"]) <= set(labels), "test punya label yang tidak ada di train"
for d in (train_df, val_df, test_df):
    d["label"] = d["intent"].map(label2id)
    assert d["label"].notna().all()
with open(WORK / "label_mapping.json", "w", encoding="utf-8") as f:
    json.dump({"label2id": label2id, "id2label": id2label}, f, indent=2)
""")

md("## Tokenisasi")
code("""
tokenizer = AutoTokenizer.from_pretrained(CONFIG["MODEL_NAME"])


class Ds(torch.utils.data.Dataset):
    def __init__(self, df):
        enc = tokenizer(
            df["text_norm"].tolist(), truncation=True, max_length=MAX_LENGTH
        )
        self.items = [
            {
                "input_ids": enc["input_ids"][i],
                "attention_mask": enc["attention_mask"][i],
                "labels": int(df["label"].iloc[i]),
            }
            for i in range(len(df))
        ]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


for name, d in (("train", train_df), ("val", val_df), ("test", test_df)):
    full_len = np.array(
        [len(x) for x in tokenizer(d["text_norm"].tolist())["input_ids"]]
    )
    print(f"{name}: % truncated (len > {MAX_LENGTH}) =", (full_len > MAX_LENGTH).mean() * 100)

train_ds, val_ds, test_ds = Ds(train_df), Ds(val_df), Ds(test_df)
collator = DataCollatorWithPadding(tokenizer)
""")

md("## Fungsi training + evaluasi per seed")
code("""
import gc

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def compute_metrics(eval_pred):
    logits, y = eval_pred
    pred = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
    }


# Warmup steps computed explicitly (no automatic ratio), identical for every seed:
#   n_gpu                 = max(1, torch.cuda.device_count())
#   effective_train_batch = per_device_train_batch_size * n_gpu * gradient_accumulation_steps
#   steps_per_epoch       = ceil(len(train) / effective_train_batch)
#   total_steps           = steps_per_epoch * num_train_epochs
#   warmup_steps          = ceil(0.06 * total_steps)
n_gpu = max(1, torch.cuda.device_count())
grad_accum = CONFIG["gradient_accumulation_steps"]
effective_train_batch = CONFIG["per_device_train_batch_size"] * n_gpu * grad_accum
steps_per_epoch = math.ceil(len(train_df) / effective_train_batch)
total_steps = steps_per_epoch * CONFIG["num_train_epochs"]
warmup_steps = math.ceil(CONFIG["warmup_fraction"] * total_steps)
CONFIG.update(
    {
        "n_gpu": n_gpu,
        "effective_train_batch": effective_train_batch,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
    }
)
print(
    f"n_gpu={n_gpu} effective_train_batch={effective_train_batch} "
    f"steps_per_epoch={steps_per_epoch} total_steps={total_steps} "
    f"warmup_steps={warmup_steps}"
)

tr_params = inspect.signature(Trainer.__init__).parameters
if "processing_class" in tr_params:
    tok_kw = {"processing_class": tokenizer}
    print("Trainer tokenizer argument used: processing_class")
else:
    tok_kw = {"tokenizer": tokenizer}
    print("Trainer tokenizer argument used: tokenizer")


def run_seed(seed):
    t_seed = time.perf_counter()
    out = WORK / f"seed_{seed}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"========== seed {seed} -> {out} ==========")
    set_seed(seed)  # before model init: classifier head init depends on seed

    model = AutoModelForSequenceClassification.from_pretrained(
        CONFIG["MODEL_NAME"],
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
    )
    ta_kwargs = {
        "output_dir": f"{CONFIG['checkpoint_dir']}/seed_{seed}",
        "learning_rate": CONFIG["learning_rate"],
        "per_device_train_batch_size": CONFIG["per_device_train_batch_size"],
        "per_device_eval_batch_size": CONFIG["per_device_eval_batch_size"],
        "gradient_accumulation_steps": grad_accum,
        "num_train_epochs": CONFIG["num_train_epochs"],
        "weight_decay": CONFIG["weight_decay"],
        "warmup_steps": warmup_steps,
        "fp16": CUDA,
        "eval_strategy": CONFIG["eval_save_strategy"],
        "save_strategy": CONFIG["eval_save_strategy"],
        "logging_strategy": CONFIG["logging_strategy"],
        "load_best_model_at_end": CONFIG["load_best_model_at_end"],
        "metric_for_best_model": CONFIG["metric_for_best_model"],
        "save_total_limit": CONFIG["save_total_limit"],
        "report_to": CONFIG["report_to"],
        "seed": seed,
    }
    try:
        args = TrainingArguments(**ta_kwargs)
    except TypeError as e:
        raise RuntimeError(
            f"TrainingArguments rejected an argument with transformers "
            f"{transformers.__version__}: {e}. kwargs={sorted(ta_kwargs)}"
        ) from e
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        compute_metrics=compute_metrics,
        **tok_kw,
    )

    # ---- training
    train_out = trainer.train()
    train_runtime = train_out.metrics.get("train_runtime")
    print("train metrics:", train_out.metrics)

    # Save logs first, so they exist even if the step-count assertion below fails.
    log_history = list(trainer.state.log_history)
    with open(out / "log_history.json", "w", encoding="utf-8") as f:
        json.dump(log_history, f, indent=2)

    # Epoch table: one train loss per epoch (logging_strategy="epoch") + eval metrics.
    epoch_rows = []
    for e in log_history:
        if "eval_loss" in e:
            ep = round(e["epoch"])
            tl = [
                x["loss"] for x in log_history
                if "loss" in x and round(x["epoch"]) == ep
            ]
            epoch_rows.append(
                {
                    "epoch": ep,
                    "train_loss": tl[-1] if tl else None,
                    "eval_loss": e["eval_loss"],
                    "eval_accuracy": e.get("eval_accuracy"),
                    "eval_macro_f1": e.get("eval_macro_f1"),
                }
            )
    epoch_df = pd.DataFrame(
        epoch_rows,
        columns=["epoch", "train_loss", "eval_loss", "eval_accuracy", "eval_macro_f1"],
    )
    epoch_df.to_csv(out / "epoch_log.csv", index=False)
    print(epoch_df)

    assert trainer.state.max_steps == total_steps, (
        f"seed {seed}: trainer.state.max_steps={trainer.state.max_steps} != computed "
        f"total_steps={total_steps} (n_gpu={n_gpu}, effective_train_batch="
        f"{effective_train_batch}, steps_per_epoch={steps_per_epoch}); warmup_steps="
        f"{warmup_steps} was computed from the wrong total."
    )

    val_best = trainer.evaluate(val_ds, metric_key_prefix="val")
    print("val (model terbaik):", val_best)

    # ---- test (once per seed)
    pred_out = trainer.predict(test_ds, metric_key_prefix="test")
    print("test metrics:", pred_out.metrics)
    logits = pred_out.predictions
    y_true = pred_out.label_ids
    y_pred = np.argmax(logits, axis=-1)
    test_acc = accuracy_score(y_true, y_pred)
    test_f1 = f1_score(y_true, y_pred, average="macro")
    print(f"seed {seed} test accuracy:", test_acc, "| macro-F1:", test_f1)

    if seed == APP_SEED:
        trainer.save_model(str(out / "model"))
        tokenizer.save_pretrained(str(out / "model"))
        print("app model saved to", out / "model")

    z = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(z)
    probs = probs / probs.sum(axis=1, keepdims=True)
    confidence = probs.max(axis=1)
    prob_true = probs[np.arange(len(y_true)), y_true]
    correct = y_true == y_pred

    pred_df = pd.DataFrame(
        {
            "row_index": test_df.index,
            "text_norm": test_df["text_norm"],
            "instruction": test_df["instruction"],
            "true_label": [id2label[i] for i in y_true],
            "pred_label": [id2label[i] for i in y_pred],
            "confidence": confidence,
            "prob_true_label": prob_true,
            "correct": correct,
        }
    )
    pred_df.to_csv(out / "test_predictions.csv", index=False)
    wrong_df = pred_df.loc[~pred_df["correct"]].rename(
        columns={"true_label": "true", "pred_label": "pred"}
    )[["row_index", "text_norm", "instruction", "true", "pred", "confidence"]]
    wrong_df.to_csv(out / "wrong_predictions.csv", index=False)
    n_wrong = len(wrong_df)
    print("n_wrong:", n_wrong)

    rep = classification_report(
        y_true, y_pred, labels=list(range(len(labels))), target_names=labels,
        output_dict=True, zero_division=0,
    )
    pd.DataFrame(rep).T.to_csv(out / "test_classification_report.csv")

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(out / "confusion_matrix.csv")
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"Confusion matrix (test, seed {seed})")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=120)
    plt.close(fig)

    best_ckpt = trainer.state.best_model_checkpoint
    best_epoch = None
    if best_ckpt:
        best_step = int(Path(best_ckpt).name.split("-")[-1])
        for e in log_history:
            if "eval_loss" in e and e.get("step") == best_step:
                best_epoch = e["epoch"]
    metrics = {
        "seed": seed,
        "is_app_model": seed == APP_SEED,
        "test": {"accuracy": float(test_acc), "macro_f1": float(test_f1)},
        "val_best": {k: float(v) for k, v in val_best.items() if isinstance(v, float)},
        "best_checkpoint": best_ckpt,
        "best_checkpoint_epoch": best_epoch,
        "n_wrong": n_wrong,
        "train_runtime_seconds": train_runtime,
        "seed_wall_clock_seconds": time.perf_counter() - t_seed,
        "gpu_name": torch.cuda.get_device_name(0),
        "config": {**CONFIG, "SEED": seed},
        "env": ENV,
    }
    with open(out / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    short = ("seed", "test", "n_wrong", "train_runtime_seconds", "seed_wall_clock_seconds")
    print(json.dumps({k: metrics[k] for k in short}, indent=2))

    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()
    return metrics
""")

md("## Jalankan semua seed")
code("""
seed_metrics = [run_seed(s) for s in SEEDS]
""")

md("""
## Ringkasan multi-seed

Mean dan std metrik test lintas seed. `std_sample` = standar deviasi sampel
(ddof=1, n-1); `std_population` (ddof=0) juga dicatat. Seed 42 adalah model
aplikasi; seed lain hanya untuk statistik ini.
""")
code("""
rows = [
    {
        "seed": m["seed"],
        "test_accuracy": m["test"]["accuracy"],
        "test_macro_f1": m["test"]["macro_f1"],
        "n_wrong": m["n_wrong"],
        "best_checkpoint_epoch": m["best_checkpoint_epoch"],
        "train_runtime_seconds": m["train_runtime_seconds"],
        "seed_wall_clock_seconds": m["seed_wall_clock_seconds"],
    }
    for m in seed_metrics
]
summary_df = pd.DataFrame(rows)
summary_df.to_csv(WORK / "seed_summary.csv", index=False)
print(summary_df)

agg = {}
for col in ("test_accuracy", "test_macro_f1"):
    v = summary_df[col].to_numpy(dtype=float)
    agg[col] = {
        "mean": float(v.mean()),
        "std_sample": float(v.std(ddof=1)) if len(v) > 1 else None,
        "std_population": float(v.std(ddof=0)),
        "min": float(v.min()),
        "max": float(v.max()),
        "n_seeds": int(len(v)),
    }
seed_summary = {
    "seeds": SEEDS,
    "app_seed": APP_SEED,
    "per_seed": rows,
    "aggregate": agg,
    "gpu_name": torch.cuda.get_device_name(0),
    "notebook_wall_clock_seconds": time.perf_counter() - T0,
    "env": ENV,
}
with open(WORK / "seed_summary.json", "w", encoding="utf-8") as f:
    json.dump(seed_summary, f, indent=2)
print(json.dumps(seed_summary, indent=2))
""")

nb = nbf.v4.new_notebook()
nb.cells = CELLS
nb.metadata["kernelspec"] = {
    "display_name": "Python 3",
    "language": "python",
    "name": "python3",
}
nbf.validate(nb)
for i, c in enumerate(nb.cells):
    if c.cell_type == "code":
        compile(c.source, f"cell{i}", "exec")
out = Path(__file__).parent / "speech-recognition.ipynb"
nbf.write(nb, out)
print("wrote", out)
