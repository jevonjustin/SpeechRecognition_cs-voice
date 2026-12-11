"""Uji integrasi (lambat, opt-in): multi-giliran lewat aplikasi lengkap dan kesetaraan streaming_client.

    RUN_INTEGRATION=1 .venv/Scripts/python.exe -m pytest tests/test_multiturn_integration.py -v

Butuh eval_cs/.venv-eval, eval_cs/.venv-live, model ASR lokal, dan rekaman spk01 (DEV). Menjalankan aplikasi pada
port 8766/9092 (bukan 8765/9090, supaya tidak mengenai aplikasi yang sedang dipakai); functest menolak jalan bila
port sudah terpakai. Satu model sekali jalan (sumber daya berat dijalankan berurutan).
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PY_EVAL = ROOT / "eval_cs" / ".venv-eval" / "Scripts" / "python.exe"

pytestmark = pytest.mark.skipif(os.environ.get("RUN_INTEGRATION") != "1" or not PY_EVAL.is_file(),
                                reason="uji integrasi: set RUN_INTEGRATION=1 (butuh .venv-eval/.venv-live + model)")


def test_streaming_client_identical_on_dev_messages(tmp_path):
    out = tmp_path / "equiv.json"
    r = subprocess.run([str(PY_EVAL), "tests/equiv_streaming_client.py", "--out", str(out)], cwd=str(ROOT),
                       capture_output=True, text=True, timeout=1800, check=False)
    assert r.returncode == 0, r.stdout + r.stderr
    res = json.loads(out.read_text(encoding="utf-8"))
    assert res["n"] > 0 and res["identical"] == res["n"] and res["text_frames_sent"] == 0


@pytest.mark.parametrize("model", ["finetuned", "baseline"])
def test_multiturn_turns_are_isolated(model, tmp_path):
    out = tmp_path / f"multiturn_{model}.json"
    r = subprocess.run([str(PY_EVAL), "-m", "app.functest", "multiturn", "--model", model, "--port", "8766",
                        "--asr-port", "9092", "--gaps", "2.0", "1.0", "5.0", "--exit", "quit", "--out", str(out)],
                       cwd=str(ROOT), capture_output=True, text=True, timeout=1800, check=False)
    assert out.is_file(), r.stdout + r.stderr
    res = json.loads(out.read_text(encoding="utf-8"))
    bad = [(g["gap_s"], t["id"], t["final"]) for g in res.get("multiturn", []) for t in g["turns"] if not t["ok"]]
    assert all(res["checks"].values()), (res["checks"], bad)
