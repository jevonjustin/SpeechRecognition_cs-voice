"""Klasifikasi intent RoBERTa di backend (CPU, batch 1), dimuat SEKALI saat aplikasi start.

Model, label, tokenisasi sama dengan eval_cs/eval_intent.py: artifacts/roberta-base-gpu/seed_42/model
(local_files_only), label_mapping.json dicek sama dengan config.id2label, input = common.text_norm(teks final)
(dikerjakan app.replies.build_reply), truncation=True, max_length = eval_intent.MAX_LENGTH (24), softmax.
inference_ms = perf_counter sekitar tokenisasi + forward + softmax (definisi total_ms eval_intent).
"""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval_cs"))
import common
from eval_intent import MAX_LENGTH

WARMUP_TEXT = "i want to track my order"


class IntentClassifier:
    def __init__(self, model_dir: Path = common.ROBERTA_DIR, label_mapping: Path = common.LABEL_MAPPING,
                 threads: int = 4):
        self.model_dir, self.label_mapping, self.threads = Path(model_dir), Path(label_mapping), threads
        self.tok = self.model = self.id2label = None
        self.load_info: dict = {}
        self._lock = threading.Lock()  # satu inference sekaligus (batch 1)

    def load(self) -> dict:
        import torch
        import transformers
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        t0 = time.perf_counter()
        torch.set_num_threads(self.threads)
        self.tok = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(str(self.model_dir), local_files_only=True)
        self.model.eval()
        self.model.to("cpu")
        lm = json.loads(self.label_mapping.read_text(encoding="utf-8"))
        id2label = {int(k): v for k, v in lm["id2label"].items()}
        cfg = {int(k): v for k, v in self.model.config.id2label.items()}
        if id2label != cfg:
            raise RuntimeError("label_mapping.json tidak sama dengan config.id2label model")
        if {v: k for k, v in id2label.items()} != lm["label2id"]:
            raise RuntimeError("label2id tidak konsisten dengan id2label")
        self.id2label = id2label
        t_loaded = time.perf_counter()
        warm = self.classify(common.text_norm(WARMUP_TEXT))
        t1 = time.perf_counter()
        self.load_info = {"model_dir": str(self.model_dir), "label_mapping": str(self.label_mapping),
                          "n_labels": len(id2label), "max_length": MAX_LENGTH, "threads": self.threads,
                          "load_s": round(t_loaded - t0, 3), "warmup_s": round(t1 - t_loaded, 3),
                          "load_total_s": round(t1 - t0, 3), "warmup_text": WARMUP_TEXT,
                          "warmup_intent": warm["intent"], "warmup_inference_ms": warm["inference_ms"],
                          "torch": torch.__version__, "transformers": transformers.__version__}
        return self.load_info

    @property
    def labels(self) -> list[str]:
        return [self.id2label[i] for i in sorted(self.id2label)]

    def classify(self, tn: str) -> dict:
        """tn = text_norm. Hasil: intent, confidence, top3 [{intent, confidence}], inference_ms, ..."""
        import torch

        with self._lock, torch.inference_mode():
            t0 = time.perf_counter()
            enc = self.tok(tn, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
            t1 = time.perf_counter()
            probs = torch.softmax(self.model(**enc).logits, dim=-1)[0]
            t2 = time.perf_counter()
            top = torch.topk(probs, 3)
        top3 = [{"intent": self.id2label[int(i)], "confidence": round(float(v), 6)}
                for v, i in zip(top.values, top.indices, strict=True)]
        return {"intent": top3[0]["intent"], "confidence": top3[0]["confidence"], "top3": top3,
                "tokenize_ms": round((t1 - t0) * 1000, 3), "forward_ms": round((t2 - t1) * 1000, 3),
                "inference_ms": round((t2 - t0) * 1000, 3), "n_tokens": int(enc["input_ids"].shape[1])}


class IntentService:
    """Classifier + ReplyBook + opsi (ambang, echo nomor). Pemuatan model di thread latar saat backend start."""

    def __init__(self, book, threshold: float = 0.5, echo_number: bool = True, threads: int = 4):
        self.book, self.threshold, self.echo_number = book, threshold, echo_number
        self.clf = IntentClassifier(threads=threads)
        self.ready = threading.Event()
        self.error: str | None = None
        self.load_info: dict = {}

    def load(self) -> None:
        try:
            self.load_info = self.clf.load()
            if self.clf.labels != self.book.labels:
                raise RuntimeError("urutan/daftar label model berbeda dengan label yang dipakai validasi replies.json")
        except Exception as e:  # noqa: BLE001
            self.error = f"{type(e).__name__}: {e}"
        finally:
            self.ready.set()

    def respond(self, text: str) -> dict:
        from .replies import build_reply

        return build_reply(text, self.clf.classify, self.book, self.threshold, self.echo_number)

    def config(self) -> dict:
        return {"threshold": self.threshold, "echo_number": self.echo_number, "replies_json": self.book.source,
                "number_intents": self.book.number_intents, "threads": self.clf.threads}
