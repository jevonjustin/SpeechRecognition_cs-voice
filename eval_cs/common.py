# ruff: noqa: BLE001, S110
"""Helper bersama untuk pipeline evaluasi eval_cs.

Import tingkat atas hanya stdlib + numpy. Paket lain (soundfile, transformers, pandas) diimpor lazy
di dalam fungsi, supaya modul ini jalan di .venv-eval maupun .venv-live. Modul ini TIDAK boleh
mengimpor whisper_live, jiwer, atau torch.
"""
from __future__ import annotations

import csv
import datetime as _dt
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

EVAL_DIR = Path(__file__).resolve().parent
ROOT = EVAL_DIR.parent
RECORDINGS = EVAL_DIR / "recordings"
NOISE_FILE = EVAL_DIR / "noise" / "demand_pcafeter_ch01.wav"
DERIVED = EVAL_DIR / "derived"
RESULTS = EVAL_DIR / "results"
SENTENCES_CSV = EVAL_DIR / "sentences.csv"
LOG_DIR = ROOT / ".orkestrasi" / "logs"

_K2 = ROOT / "artifacts" / "asr" / "k2" / "run" / "artifacts"
CT2_FINETUNED = _K2 / "ct2_model"
CT2_BASELINE = _K2 / "ct2_baseline"
HF_TOKENIZER_DIR = _K2 / "hf_model"
ROBERTA_DIR = ROOT / "artifacts" / "roberta-base-gpu" / "seed_42" / "model"
LABEL_MAPPING = ROOT / "artifacts" / "roberta-base-gpu" / "label_mapping.json"

SAMPLE_RATE = 16000
CONDITIONS = ("clean", "snr10", "snr5")


# ---------------------------------------------------------------- data
def load_sentences() -> list[dict]:
    with open(SENTENCES_CSV, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def list_speakers() -> list[str]:
    if not RECORDINGS.is_dir():
        return []
    return sorted(p.name for p in RECORDINGS.iterdir() if p.is_dir())


def list_conditions() -> list[str]:
    return list(CONDITIONS)


def audio_path(condition: str, speaker: str, sid: str, derived: Path | None = None) -> Path:
    """clean -> recordings/<spk>/<id>.wav; snr10/snr5 -> derived/<cond>/<spk>/<id>.wav."""
    if condition == "clean":
        return RECORDINGS / speaker / f"{sid}.wav"
    if condition in CONDITIONS:
        return (derived or DERIVED) / condition / speaker / f"{sid}.wav"
    raise ValueError(f"kondisi tidak dikenal: {condition!r} (pilih {CONDITIONS})")


# ---------------------------------------------------------------- teks
def text_norm(s: str) -> str:
    """Normalisasi input RoBERTa: lowercase, hapus [^\\w\\s], rapikan spasi.

    Sama dengan norm() yang dipakai membuat kolom text_norm di splits (scripts/dedup_split.py).
    """
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", s.lower())).strip()


def get_whisper_normalizer():
    """EnglishTextNormalizer Whisper dengan english_spelling_mapping dari normalizer.json K2.

    Sama dengan EnglishTextNormalizer(processor.tokenizer.english_spelling_normalizer) di K2/K3:
    atribut tokenizer itu dibaca dari normalizer.json di hf_model. Di sini file dibaca langsung
    (tanpa memuat tokenizer) agar tidak bergantung pada versi transformers.
    """
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

    with open(HF_TOKENIZER_DIR / "normalizer.json", encoding="utf-8") as f:
        mapping = json.load(f)
    return EnglishTextNormalizer(mapping)


# ---------------------------------------------------------------- audio
def audio_duration(path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / w.getframerate()


def read_wav_float(path):
    """Return (float32 mono/multi array in [-1,1], sample_rate)."""
    import soundfile as sf

    data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    return data, sr


def write_wav_int16(path, x, sr: int = SAMPLE_RATE) -> None:
    """Tulis float [-1,1] (atau int16) sebagai PCM16 mono."""
    import soundfile as sf

    x = np.asarray(x)
    if x.dtype != np.int16:
        x = np.clip(np.round(x * 32768.0), -32768, 32767).astype(np.int16)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), x, sr, subtype="PCM_16")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- progress log
def progress_logger(task_name: str):
    """Tulis PID di awal dan baris 'n/total timestamp' ke .orkestrasi/logs/<task>.log.

    Pakai: log = progress_logger("p4_offline"); log(n, total, note="").
    """
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    path = LOG_DIR / f"{task_name}.log"
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"PID {os.getpid()} start {_dt.datetime.now().astimezone().isoformat()}\n")

    def log(n: int, total: int, note: str = "") -> None:
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"{n}/{total} {_dt.datetime.now().astimezone().isoformat()} {note}\n".rstrip() + "\n")

    log.path = path
    return log


# ---------------------------------------------------------------- env metadata
_UNKNOWN = "UNKNOWN"
_PACKAGES = [
    "numpy", "pandas", "soundfile", "scipy", "torch", "transformers", "tokenizers",
    "huggingface-hub", "faster-whisper", "ctranslate2", "jiwer", "whisper-live",
    "websockets", "websocket-client", "av", "sounddevice",
]
_OVERLAYS = {
    "ded574b5-45a0-4f42-8737-46345c09c238": "Best performance",
    "3af9b8d9-7c97-431d-ad78-34a8bfea439f": "Better performance",
    "961cc777-2547-4f9d-8174-7d86181b8a7a": "Best power efficiency",
    "00000000-0000-0000-0000-000000000000": "Balanced (default overlay)",
}


def _warn_unknown(field: str) -> None:
    print(f"PERINGATAN: field '{field}' tidak terbaca (UNKNOWN); tanyakan ke user.", file=sys.stderr)


def _git(*args) -> str | None:
    try:
        r = subprocess.run(["git", *args], cwd=ROOT, check=False, capture_output=True, text=True, timeout=30)
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        return None


def _pkg_versions() -> dict:
    from importlib import metadata

    out = {}
    for p in _PACKAGES:
        try:
            out[p] = metadata.version(p)
        except Exception:
            out[p] = None
    return out


def _cpu_name() -> str | None:
    try:
        if sys.platform == "win32":
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            ) as k:
                return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
    except Exception:
        pass
    name = platform.processor()
    return name or None


def _power_scheme() -> dict | None:
    try:
        r = subprocess.run(["powercfg", "-getactivescheme"], check=False, capture_output=True, text=True, timeout=15)
        m = re.search(r"GUID:\s*([0-9a-fA-F-]{36})\s*\((.*?)\)", r.stdout)
        if m:
            return {"guid": m.group(1).lower(), "name": m.group(2)}
    except Exception:
        pass
    return None


def _power_mode_overlay() -> dict | None:
    """Windows 11 power mode overlay via powrprof.PowerGetEffectiveOverlayScheme."""
    try:
        import ctypes
        from ctypes import wintypes

        class GUID(ctypes.Structure):
            _fields_ = [("Data1", wintypes.DWORD), ("Data2", wintypes.WORD),
                        ("Data3", wintypes.WORD), ("Data4", ctypes.c_ubyte * 8)]

        g = GUID()
        fn = ctypes.windll.powrprof.PowerGetEffectiveOverlayScheme
        rc = fn(ctypes.byref(g))
        if rc != 0:
            return None
        d4 = bytes(g.Data4)
        guid = f"{g.Data1:08x}-{g.Data2:04x}-{g.Data3:04x}-{d4[:2].hex()}-{d4[2:].hex()}"
        return {"guid": guid, "name": _OVERLAYS.get(guid, guid)}
    except Exception:
        return None


def _charger() -> dict | None:
    try:
        import ctypes
        from ctypes import wintypes

        class SPS(ctypes.Structure):
            _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte),
                        ("BatteryLifePercent", ctypes.c_ubyte), ("SystemStatusFlag", ctypes.c_ubyte),
                        ("BatteryLifeTime", wintypes.DWORD), ("BatteryFullLifeTime", wintypes.DWORD)]

        s = SPS()
        if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s)):
            return None
        ac = {0: "offline (battery)", 1: "online (charger)", 255: "unknown"}.get(
            s.ACLineStatus, str(s.ACLineStatus))
        pct = None if s.BatteryLifePercent == 255 else int(s.BatteryLifePercent)
        return {"ac_line_status": int(s.ACLineStatus), "ac_line": ac, "battery_percent": pct}
    except Exception:
        return None


def env_metadata(cpu_threads=None, extra: dict | None = None) -> dict:
    """Metadata lingkungan eksekusi. Field tak terbaca -> 'UNKNOWN' + peringatan stderr.

    Git dirty = `git status --porcelain --untracked-files=no` tidak kosong (file untracked
    diabaikan; pipeline ini sendiri menambah file baru yang belum di-commit).
    """
    sha = _git("rev-parse", "HEAD")
    porcelain = _git("status", "--porcelain", "--untracked-files=no")
    meta = {
        "timestamp": _dt.datetime.now().astimezone().isoformat(),
        "git_commit": sha or _UNKNOWN,
        "git_dirty": (porcelain != "") if porcelain is not None else _UNKNOWN,
        "git_dirty_rule": "git status --porcelain --untracked-files=no non-empty",
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "venv": Path(sys.prefix).name,
        "packages": _pkg_versions(),
        "cpu_threads": cpu_threads if cpu_threads is not None else _UNKNOWN,
        "cpu_name": _cpu_name() or _UNKNOWN,
        "cpu_logical_cores": os.cpu_count() or _UNKNOWN,
        "power_scheme": _power_scheme() or _UNKNOWN,
        "power_mode_overlay": _power_mode_overlay() or _UNKNOWN,
        "charger": _charger() or _UNKNOWN,
    }
    for k in ("git_commit", "git_dirty", "cpu_threads", "cpu_name", "cpu_logical_cores",
              "power_scheme", "power_mode_overlay", "charger"):
        if meta[k] == _UNKNOWN:
            _warn_unknown(k)
    if extra:
        meta.update(extra)
    return meta


# ---------------------------------------------------------------- hasil
def _meta_path(csv_path) -> Path:
    p = Path(csv_path)
    stem = p.name.removesuffix(".csv")
    return p.parent / (stem + ".meta.json")


def write_results(df_or_rows, csv_path, meta: dict | None = None, cpu_threads=None) -> Path:
    """Tulis CSV + sidecar <nama>.meta.json (env metadata + parameter run dari `meta`)."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(df_or_rows, "to_csv"):
        df_or_rows.to_csv(csv_path, index=False, encoding="utf-8")
        n_rows = len(df_or_rows)
    else:
        rows = list(df_or_rows)
        cols: list[str] = []
        for r in rows:
            for k in r:
                if k not in cols:
                    cols.append(k)
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        n_rows = len(rows)
    full = env_metadata(cpu_threads=cpu_threads)
    full["csv_file"] = csv_path.name
    full["csv_sha256"] = sha256_file(csv_path)
    full["n_rows"] = n_rows
    full["run_parameters"] = meta or {}
    mp = _meta_path(csv_path)
    with open(mp, "w", encoding="utf-8") as f:
        json.dump(full, f, indent=2, ensure_ascii=False, default=str)
    return mp


def read_results_meta(csv_path) -> dict:
    with open(_meta_path(csv_path), encoding="utf-8") as f:
        return json.load(f)
