# ruff: noqa: ISC004
"""Ringkas hasil evaluasi eval_cs: WER/CER, error per kalimat, timing, intent, ambang confidence, SNR noisy.

Semua angka dihitung dari file input (tidak ada angka ketikan tangan). Jalan di .venv-eval (jiwer, pandas,
numpy); tidak mengimpor whisper_live.

Metodologi:
- WER/CER korpus: jiwer.process_words / process_characters atas list (ref_norm, hyp_norm); S/D/I/H dijumlah
  atas seluruh kalimat; WER = (S+D+I)/(S+D+H). Hipotesis kosong dibiarkan "" (jiwer menerimanya); ref kosong
  tidak boleh ada (assert).
- Baris streaming dengan status != ok TIDAK dibuang (hipotesis apa adanya); jumlahnya dilaporkan di
  n_status_not_ok.
- Heuristik halusinasi: kata hyp > 2x kata ref ATAU I >= 3.
- Heuristik digit-split: ref_norm punya token angka >= 4 digit yang tidak muncul sebagai token di hyp_norm,
  dan hyp_norm punya >= 3 token yang terdiri dari satu digit atau kata angka (zero..nine) berurutan
  (angka terpecah/dieja) .
- p95 = numpy.percentile(..., 95, method="linear").
- Streaming punya dimensi grouping tambahan `preset` (kolom `preset` di CSV streaming; CSV lama tanpa kolom itu
  diberi preset "legacy_native_commit"; baris offline memakai "-"). Intent: bila intent_predictions.csv tidak
  punya kolom `preset`, preset streaming diambil dari CSV streaming hanya bila tepat satu preset; kalau lebih,
  diberi "UNASSIGNED" (UNKNOWN) dan dicatat.
- `--ids`: semua tabel ASR/intent dibatasi ke id itu. `--compare-offline-same-ids`: asr_metrics_same_ids.csv
  berisi streaming dan offline (mode "offline_same_ids") pada (speaker,id) x kondisi x model yang sama persis
  dengan tiap grup streaming (preset x model x kondisi).
"""
from __future__ import annotations

import argparse
import re
import sys
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common

JIWER_VERSION = metadata.version("jiwer")
P95_METHOD = "linear"
THRESHOLDS = [round(0.3 + 0.1 * i, 1) for i in range(7)]
SCOPES = ("all", "standard", "contains_number")
NUM_WORDS = {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "oh"}
KEY = ["mode", "preset", "run_index", "model", "condition"]
DATASETS = ("dev", "test")
DATASET_NOTE = ("dev = spk01 (set pengembangan: pilih preset/parameter), test = spk02-05 (set uji: jangan dipakai "
                "untuk memilih parameter). Kolom dataset/run_index kosong pada CSV lama diisi dev / 1.")
LEGACY_PRESET = "legacy_native_commit"
STREAM_TIME_COLS = ["t_first_partial_s", "t_final_after_end_s", "t_final_after_speech_end_s",
                    "t_native_commit_after_speech_end_s", "t_endpoint_after_speech_end_s",
                    "t_cover_after_speech_end_s",
                    "ready_s", "wall_until_final_s", "wall_s"]
STATUSES = ["ok", "final_timeout", "no_speech_detected", "error"]


# ---------------------------------------------------------------- IO
def read_csv(path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")


def to_num(df: pd.DataFrame, cols) -> pd.DataFrame:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c].replace("", np.nan), errors="coerce")
        else:
            df[c] = np.nan
    return df


def to_bool(s: pd.Series) -> pd.Series:
    return s.str.strip().str.lower().isin(["true", "1", "yes"])


def p95(x) -> float:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return float(np.percentile(x, 95, method=P95_METHOD)) if len(x) else float("nan")


def stat(x, prefix) -> dict:
    x = pd.Series(x, dtype=float).dropna()
    if x.empty:
        return {f"{prefix}_{k}": np.nan for k in ("mean", "median", "p95", "min", "max")}
    return {f"{prefix}_mean": x.mean(), f"{prefix}_median": x.median(), f"{prefix}_p95": p95(x),
            f"{prefix}_min": x.min(), f"{prefix}_max": x.max()}


# ---------------------------------------------------------------- ASR
def load_asr(path, mode: str, offline_dataset: str = "dev") -> pd.DataFrame:
    df = read_csv(path)
    for c in ("speaker", "id", "group", "condition", "model", "hyp_raw", "hyp_norm", "ref_norm"):
        if c not in df.columns:
            raise SystemExit(f"{path}: kolom wajib '{c}' tidak ada")
    if "status" not in df.columns:
        df["status"] = "ok"
    df = to_num(df, ["audio_duration_s", "inference_s", "rtf", "tail_silence_s", "n_partials",
                     "final_wait_s", "speech_end_true_s", *STREAM_TIME_COLS])
    if mode == "streaming":
        if "preset" not in df.columns:
            df["preset"] = LEGACY_PRESET
        df["preset"] = df["preset"].where(df["preset"].str.strip() != "", LEGACY_PRESET)
        if "run_index" not in df.columns:
            df["run_index"] = "1"
        df["run_index"] = df["run_index"].str.strip().where(df["run_index"].str.strip() != "", "1")
        default_ds = "dev"  # CSV streaming lama = spk01 = DEV
    else:
        df["preset"] = "-"
        df["run_index"] = "-"
        default_ds = offline_dataset
    if "dataset" not in df.columns:
        df["dataset"] = default_ds
    df["dataset"] = df["dataset"].str.strip().str.lower().where(df["dataset"].str.strip() != "", default_ds)
    bad = sorted(set(df["dataset"]) - set(DATASETS))
    if bad:
        raise SystemExit(f"{path}: nilai dataset tidak valid {bad}; harus salah satu dari {DATASETS}")
    df.insert(0, "mode", mode)
    df.insert(1, "preset", df.pop("preset"))
    df.insert(2, "run_index", df.pop("run_index"))
    assert (df["ref_norm"].str.strip() != "").all(), f"{path}: ada ref_norm kosong"
    return df


def words_counts(refs, hyps) -> dict:
    import jiwer

    o = jiwer.process_words(list(refs), list(hyps))
    c = jiwer.process_characters(list(refs), list(hyps))
    s, d, i, h = o.substitutions, o.deletions, o.insertions, o.hits
    n = s + d + h
    return {"n_ref_words": n, "WER": o.wer, "CER": c.cer, "S": s, "D": d, "I": i, "H": h,
            "S_rate": s / n, "D_rate": d / n, "I_rate": i / n,
            "CER_S": c.substitutions, "CER_D": c.deletions, "CER_I": c.insertions, "CER_H": c.hits}


def asr_metrics(asr: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (mode, preset, run, model, cond), g in asr.groupby(KEY, sort=True):
        for scope in SCOPES:
            gg = g if scope == "all" else g[g["group"] == scope]
            if gg.empty:
                continue
            r = {"mode": mode, "preset": preset, "run_index": run, "model": model, "condition": cond,
                 "group_scope": scope,
                 "n_utts": len(gg)}
            r.update(words_counts(gg["ref_norm"], gg["hyp_norm"]))
            r["n_empty_hyp"] = int((gg["hyp_norm"].str.strip() == "").sum())
            r["n_status_not_ok"] = int((gg["status"] != "ok").sum()) if mode == "streaming" else np.nan
            rows.append(r)
    return pd.DataFrame(rows)


def same_ids_frame(asr: pd.DataFrame) -> pd.DataFrame:
    """Streaming apa adanya + offline dibatasi ke (speaker,id) x kondisi x model tiap grup streaming."""
    st = asr[asr["mode"] == "streaming"]
    off = asr[asr["mode"] == "offline"]
    parts = [st]
    for (preset, run, model, cond), g in st.groupby(["preset", "run_index", "model", "condition"], sort=True):
        pairs = set(zip(g["speaker"], g["id"], strict=True))
        o = off[(off["model"] == model) & (off["condition"] == cond)]
        o = o[[(a, b) in pairs for a, b in zip(o["speaker"], o["id"], strict=True)]].copy()
        o["mode"], o["preset"], o["run_index"] = "offline_same_ids", preset, run
        parts.append(o)
    return pd.concat(parts, ignore_index=True)


def per_utt(asr: pd.DataFrame) -> pd.DataFrame:
    import jiwer

    rows = []
    for r in asr.itertuples(index=False):
        o = jiwer.process_words(r.ref_norm, r.hyp_norm)
        ref_t, hyp_t = r.ref_norm.split(), r.hyp_norm.split()
        n_ref, n_hyp = len(ref_t), len(hyp_t)
        halluc = n_hyp > 2 * n_ref or o.insertions >= 3
        long_nums = [t for t in ref_t if re.fullmatch(r"\d{4,}", t)]
        hyp_set = set(hyp_t)
        run, best = 0, 0
        for t in hyp_t:
            run = run + 1 if (re.fullmatch(r"\d", t) or t in NUM_WORDS) else 0
            best = max(best, run)
        digit_split = bool(long_nums) and any(t not in hyp_set for t in long_nums) and best >= 3
        rows.append({
            "mode": r.mode, "preset": r.preset, "run_index": r.run_index, "speaker": r.speaker, "id": r.id, "group": r.group,
            "condition": r.condition, "model": r.model, "status": r.status,
            "utt_WER": o.wer, "S": o.substitutions, "D": o.deletions, "I": o.insertions,
            "ref_len": n_ref, "hyp_len": n_hyp, "len_ratio": n_hyp / n_ref,
            "flag_hallucination": halluc, "flag_digit_split": digit_split,
            "ref_norm": r.ref_norm, "hyp_norm": r.hyp_norm, "hyp_raw": r.hyp_raw,
        })
    return pd.DataFrame(rows)


def timing(asr: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (mode, preset, run, model, cond), g in asr.groupby(KEY, sort=True):
        r = {"mode": mode, "preset": preset, "run_index": run, "model": model, "condition": cond, "n": len(g)}
        if mode == "offline":
            r.update(stat(g["rtf"], "rtf"))
            r.update(stat(g["inference_s"], "inference_s"))
        else:
            for col in STREAM_TIME_COLS:
                r.update({k: v for k, v in stat(g[col], col).items() if not k.endswith(("_min", "_max"))})
                r[f"{col}_n"] = int(g[col].notna().sum())
                r[f"{col}_n_missing"] = int(g[col].isna().sum())
        r["p95_method"] = P95_METHOD
        rows.append(r)
    return pd.DataFrame(rows)


SENS_EXTRA_WAITS = (5.0, 10.0, 20.0)


def final_wait_sensitivity(asr: pd.DataFrame) -> pd.DataFrame:
    """Per model x preset x kondisi: berapa baris tercover dalam final_wait_s alternatif dan WER-nya.

    Tercover dalam W: t_cover_after_speech_end_s - t_endpoint_after_speech_end_s <= W. WER atas hyp_cover_norm
    baris tercover (hyp_cover_norm = teks pesan qualifying pertama, tiba kapan pun selama koneksi terbuka).
    """
    st = asr[asr["mode"] == "streaming"]
    if st.empty or "hyp_cover_norm" not in st.columns:
        return pd.DataFrame()
    rows = []
    for (mode, preset, run, model, cond), g in st.groupby(KEY, sort=True):
        run_w = sorted(g["final_wait_s"].dropna().unique())
        waits = sorted({*run_w, *SENS_EXTRA_WAITS})
        lag = g["t_cover_after_speech_end_s"] - g["t_endpoint_after_speech_end_s"]
        for w in waits:
            cov = g[lag.notna() & (lag <= w + 1e-9)]
            r = {"mode": mode, "preset": preset, "run_index": run, "model": model, "condition": cond,
                 "final_wait_s": w,
                 "is_run_value": w in run_w, "n": len(g), "n_covered": len(cov), "n_not_covered": len(g) - len(cov)}
            if len(cov):
                r.update({k: v for k, v in words_counts(cov["ref_norm"], cov["hyp_cover_norm"]).items()
                          if k in ("n_ref_words", "WER", "S", "D", "I", "H")})
            rows.append(r)
    return pd.DataFrame(rows)


def status_counts(asr: pd.DataFrame) -> pd.DataFrame:
    rows = []
    st = asr[asr["mode"] == "streaming"]
    for (mode, preset, run, model, cond), g in st.groupby(KEY, sort=True):
        r = {"mode": mode, "preset": preset, "run_index": run, "model": model, "condition": cond, "n": len(g)}
        for s_ in STATUSES:
            r[f"n_{s_}"] = int((g["status"] == s_).sum())
        r["n_other"] = int((~g["status"].isin(STATUSES)).sum())
        rows.append(r)
    return pd.DataFrame(rows)


def hallucination_counts(pu: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (mode, preset, run, model, cond), g in pu.groupby(KEY, sort=True):
        rows.append({"mode": mode, "preset": preset, "run_index": run, "model": model, "condition": cond,
                     "n": len(g),
                     "n_flag_hallucination": int(g["flag_hallucination"].sum()),
                     "rate_flag_hallucination": float(g["flag_hallucination"].mean()),
                     "n_flag_digit_split": int(g["flag_digit_split"].sum())})
    return pd.DataFrame(rows)


def worst(pu: pd.DataFrame, n: int) -> pd.DataFrame:
    pu = pu.assign(sdi=pu["S"] + pu["D"] + pu["I"])
    parts = []
    for (_mode, _preset, _run, _model), g in pu.groupby(["mode", "preset", "run_index", "model"], sort=True):
        g = g.sort_values(["utt_WER", "sdi"], ascending=False, kind="stable").head(n)
        g = g.assign(rank=range(1, len(g) + 1))
        parts.append(g)
    cols = ["mode", "preset", "run_index", "model", "rank", "condition", "speaker", "id", "utt_WER", "S", "D", "I",
            "ref_norm", "hyp_norm", "hyp_raw"]
    return pd.concat(parts)[cols] if parts else pd.DataFrame(columns=cols)


def first_partial_table(asr: pd.DataFrame) -> pd.DataFrame:
    """Per streaming mode x preset x run x model x kondisi: pecahan utterance yang first partial-nya tiba SEBELUM
    akhir ucapan sebenarnya (t_first_partial_s < speech_end_true_s). Dasar waktu sama (lihat note di summary.md):
    t_first_partial_s dari chunk audio pertama terkirim; speech_end_true_s = detik dalam WAV dari sampel 0, dan
    chunk dikirim real time (chunk k pada t0 + k*chunk_ms). n_valid = baris dengan kedua nilai terisi."""
    st = asr[asr["mode"] == "streaming"]
    rows = []
    for (mode, preset, run, model, cond), g in st.groupby(KEY, sort=True):
        ok = g["t_first_partial_s"].notna() & g["speech_end_true_s"].notna()
        before = ok & (g["t_first_partial_s"] < g["speech_end_true_s"])
        nv = int(ok.sum())
        rows.append({"mode": mode, "preset": preset, "run_index": run, "model": model, "condition": cond,
                     "n": len(g), "n_valid": nv, "n_no_first_partial": int(g["t_first_partial_s"].isna().sum()),
                     "n_before_speech_end": int(before.sum()),
                     "frac_before_speech_end": (before.sum() / nv) if nv else np.nan,
                     "frac_before_of_all_utts": before.sum() / len(g)})
    return pd.DataFrame(rows)


def run_variation(asr: pd.DataFrame) -> pd.DataFrame:
    """Untuk (model, preset) streaming dengan >1 run_index: per run (semua kondisi digabung) WER, timeouts
    (status final_timeout), latency final (t_final_after_speech_end_s, hanya status ok) mean/median, lalu satu
    baris abs_diff_max_min per (model, preset) = maks - min antar run (= selisih mutlak bila 2 run)."""
    st = asr[asr["mode"] == "streaming"]
    rows = []
    for (model, preset), g in st.groupby(["model", "preset"], sort=True):
        runs = sorted(g["run_index"].unique(), key=lambda x: (len(x), x))
        if len(runs) < 2:
            continue
        per = []
        for run in runs:
            gg = g[g["run_index"] == run]
            wc = words_counts(gg["ref_norm"], gg["hyp_norm"])
            tf = gg["t_final_after_speech_end_s"].dropna()
            per.append({"model": model, "preset": preset, "run_index": run, "n": len(gg),
                        "WER": wc["WER"], "n_final_timeout": int((gg["status"] == "final_timeout").sum()),
                        "n_status_not_ok": int((gg["status"] != "ok").sum()), "n_final_latency": len(tf),
                        "t_final_mean": tf.mean() if len(tf) else np.nan,
                        "t_final_median": tf.median() if len(tf) else np.nan})
        rows += per
        d = {"model": model, "preset": preset, "run_index": "abs_diff_max_min", "n": len(runs)}
        for c in ("WER", "n_final_timeout", "n_status_not_ok", "t_final_mean", "t_final_median"):
            v = pd.Series([x[c] for x in per], dtype=float).dropna()
            d[c] = float(v.max() - v.min()) if len(v) else np.nan
        d["n_final_latency"] = np.nan
        rows.append(d)
    out = pd.DataFrame(rows)
    for c in ("n", "n_final_timeout", "n_status_not_ok", "n_final_latency"):
        if c in out.columns:
            out[c] = out[c].astype("Int64")
    return out


# ---------------------------------------------------------------- intent
def load_intent(path) -> pd.DataFrame:
    df = read_csv(path)
    df = to_num(df, ["confidence", "top2_conf", "total_ms", "forward_ms", "tokenize_ms"])
    df["correct"] = to_bool(df["correct"])
    df["empty_input"] = to_bool(df["empty_input"])
    return df


def attach_preset(it: pd.DataFrame, asr: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Pastikan kolom preset di intent. Mengembalikan (df, catatan)."""
    it = it.copy()
    runs = sorted(asr[asr["mode"] == "streaming"]["run_index"].unique())
    if "run_index" not in it.columns:
        r1 = runs[0] if len(runs) == 1 else "UNASSIGNED"
        it["run_index"] = np.where(it["source_mode"] == "streaming", r1, "-")
    if "dataset" not in it.columns:
        it["dataset"] = np.where(it["source_mode"] == "reference", "-", "dev")
    if "preset" in it.columns:
        return it, "kolom preset ada di intent_predictions.csv"
    st = sorted(asr[asr["mode"] == "streaming"]["preset"].unique())
    note = "intent_predictions.csv tanpa kolom preset; "
    if len(st) <= 1:
        sp = st[0] if st else LEGACY_PRESET
        it["preset"] = np.where(it["source_mode"] == "streaming", sp, "-")
        return it, note + f"preset streaming diisi dari CSV streaming ({sp})"
    it["preset"] = np.where(it["source_mode"] == "streaming", "UNASSIGNED", "-")
    return it, (note + f"streaming punya {len(st)} preset ({', '.join(st)}) -> baris intent streaming diberi "
                "UNASSIGNED (UNKNOWN); eval_intent.py perlu kolom preset")


def intent_metrics(it: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (mode, preset, run, model, cond), g in it.groupby(
            ["source_mode", "preset", "run_index", "model", "condition"], sort=True):
        r = {"source_mode": mode, "preset": preset, "run_index": run, "model": model, "condition": cond, "n": len(g),
             "n_correct": int(g["correct"].sum()), "accuracy": g["correct"].mean(),
             "n_empty_input": int(g["empty_input"].sum()), "confidence_mean": g["confidence"].mean()}
        r.update({k: v for k, v in stat(g["total_ms"], "total_ms").items() if not k.endswith(("_min", "_max"))})
        r["p95_method"] = P95_METHOD
        rows.append(r)
    return pd.DataFrame(rows)


def intent_threshold(it: pd.DataFrame) -> pd.DataFrame:
    rows = []
    sub = it[(it["source_mode"] != "reference") & (it["condition"] == "clean")]
    for (mode, preset, run, model), g in sub.groupby(["source_mode", "preset", "run_index", "model"], sort=True):
        for t in THRESHOLDS:
            ans = g[g["confidence"] >= t - 1e-9]
            nc = int(ans["correct"].sum())
            rows.append({
                "source_mode": mode, "preset": preset, "run_index": run, "model": model, "condition": "clean", "threshold": t,
                "n_total": len(g), "n_answered": len(ans), "coverage": len(ans) / len(g),
                "n_correct_answered": nc,
                "accuracy_answered": nc / len(ans) if len(ans) else np.nan,
                "error_rate_answered": (len(ans) - nc) / len(ans) if len(ans) else np.nan,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- noisy
def noisy_snr(path) -> pd.DataFrame:
    df = to_num(read_csv(path), ["snr_target_db", "snr_actual_active_db", "n_clipped"])
    df["dev"] = (df["snr_actual_active_db"] - df["snr_target_db"]).abs()
    rows = []
    for cond, g in df.groupby("condition", sort=True):
        x = g["snr_actual_active_db"]
        rows.append({
            "condition": cond, "n": len(g), "snr_target_db": g["snr_target_db"].iloc[0],
            "snr_actual_active_db_mean": x.mean(), "snr_actual_active_db_min": x.min(),
            "snr_actual_active_db_max": x.max(), "snr_actual_active_db_std": x.std(ddof=0),
            "abs_dev_from_target_max": g["dev"].max(), "n_clipped_total": int(g["n_clipped"].sum()),
            "n_vad_fallback": int((g["vad_fallback"].str.strip().str.lower() != "none").sum()),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- markdown
def fmt(v) -> str:
    if isinstance(v, (bool, np.bool_)):
        return str(v)
    if v is pd.NA:
        return "NaN"
    if isinstance(v, (float, np.floating)):
        return "NaN" if np.isnan(v) else f"{v:.4f}"
    return str(v).replace("|", "\\|").replace("\n", " ")


def md_table(df: pd.DataFrame, cols=None) -> str:
    if df is None or df.empty:
        return "_(kosong)_\n"
    df = df[cols] if cols else df
    out = ["| " + " | ".join(df.columns) + " |", "|" + "|".join("---" for _ in df.columns) + "|"]
    for row in df.itertuples(index=False):
        out.append("| " + " | ".join(fmt(v) for v in row) + " |")
    return "\n".join(out) + "\n"


def input_meta(p):
    try:
        return common.read_results_meta(p)
    except (OSError, ValueError):
        return None


def nm(d):
    return d.get("name") if isinstance(d, dict) else d


def meta_block(label: str, path) -> str:
    p = Path(path)
    s = f"- **{label}**: `{p}`\n  - sha256: `{common.sha256_file(p)}`\n"
    try:
        m = common.read_results_meta(p)
    except (OSError, ValueError):
        return s + "  - meta.json: tidak ada / tidak terbaca (UNKNOWN)\n"
    ps, pm, ch = m.get("power_scheme"), m.get("power_mode_overlay"), m.get("charger")
    chg = ch.get("ac_line") if isinstance(ch, dict) else ch
    return s + (f"  - git_commit: `{m.get('git_commit')}` (dirty: {m.get('git_dirty')}); "
                f"cpu_threads: {m.get('cpu_threads')}; power scheme: {nm(ps)}; "
                f"power mode: {nm(pm)}; charger: {chg}; timestamp: {m.get('timestamp')}\n")


def data_notes(asr: pd.DataFrame) -> list[str]:
    """Catatan yang dideteksi dari data (bukan diketik tangan)."""
    out = []
    n_mode = asr.groupby("mode").size()
    per_mode = {m: sorted(asr[asr["mode"] == m].groupby(["preset", "run_index", "model", "condition"]).size().unique())
                for m in n_mode.index}
    out.append("- Jumlah baris per mode: " + "; ".join(f"{m} = {int(n_mode[m])} baris (n per preset x run_index x model x kondisi: "
                                                     f"{', '.join(str(v) for v in per_mode[m])})"
                                                     for m in n_mode.index) + ".")
    if "streaming" in per_mode and "offline" in per_mode and per_mode["streaming"] != per_mode["offline"]:
        ids_s = set(asr[asr["mode"] == "streaming"]["id"])
        ids_o = set(asr[asr["mode"] == "offline"]["id"])
        out.append(f"- PERHATIAN: subset streaming ({len(ids_s)} id: {', '.join(sorted(ids_s))}) berbeda dari "
                   f"offline ({len(ids_o)} id). WER streaming vs offline TIDAK sebanding langsung; bandingkan "
                   "hanya pada id yang sama.")
    st = asr[asr["mode"] == "streaming"]
    if not st.empty:
        n_to = int((st["status"] != "ok").sum())
        tf = st["t_final_after_end_s"]
        out.append(f"- Streaming: {n_to} dari {len(st)} baris berstatus bukan ok (timeout/error); hipotesisnya "
                   "(segmen completed + partial menggantung) tetap dihitung dalam WER.")
        out.append(f"- Latency final: baris dengan t_final_after_end_s kosong = {int(tf.isna().sum())}; nilai negatif = "
                   f"{int((tf < 0).sum())}. Baris kosong TIDAK ikut statistik (dropna) dan dilaporkan di "
                   "`*_n_missing`; nilai negatif (final sebelum chunk terakhir terkirim) ikut statistik apa adanya.")
    out.append("- worst_errors: urut utt_WER lalu S+D+I (menurun), sort stabil (`kind=\"stable\"`), jadi seri dipecah "
               "berdasarkan urutan baris di per_utt_errors (offline lebih dulu, lalu streaming, urutan file input).")
    return out


def flat_inputs(inputs: dict) -> list[tuple[str, str]]:
    """(label, path) per file; label diberi indeks bila satu jenis input punya >1 file."""
    out = []
    for k, ps in inputs.items():
        for i, p in enumerate(ps):
            out.append((f"{k}[{i + 1}/{len(ps)}]" if len(ps) > 1 else k, p))
    return out


def check_no_duplicates(asr: pd.DataFrame) -> None:
    kc = ["mode", "preset", "run_index", "speaker", "id", "condition", "model"]
    dup = asr[asr.duplicated(kc, keep=False)]
    if not dup.empty:
        keys = dup.groupby(kc).size()
        lines = [f"  {k} x{n}" for k, n in keys.items()]
        raise SystemExit("key duplikat (mode,preset,run_index,speaker,id,condition,model) antar/di dalam file input "
                         f"({len(keys)} key):\n" + "\n".join(lines[:50]))


def meta_modes(inputs: dict) -> list[str]:
    out = []
    for k, p in flat_inputs(inputs):
        if k.startswith("noisy_log") and not Path(p).is_file():
            continue
        try:
            m = common.read_results_meta(p)
        except (OSError, ValueError):
            out.append(f"- {k}: meta tidak terbaca (UNKNOWN)")
            continue
        ch = m.get("charger")
        chg = ch.get("ac_line") if isinstance(ch, dict) else ch
        out.append(f"- {k}: power mode = {nm(m.get('power_mode_overlay'))}; charger = {chg}; "
                   f"cpu_threads = {m.get('cpu_threads')}")
    out.append("- Untuk streaming, cpu_threads server = default ctranslate2 (0); jumlah thread aktual TIDAK diukur.")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--offline", nargs="+", required=True, help="satu atau lebih CSV offline_asr")
    ap.add_argument("--offline-dataset", choices=DATASETS, default="dev",
                    help="dataset untuk CSV offline tanpa kolom dataset (default dev); harus sama dengan streaming")
    ap.add_argument("--allow-mixed", action="store_true",
                    help="izinkan dev dan test dalam satu summary (default: error)")
    ap.add_argument("--streaming", nargs="+", help="satu atau lebih CSV streaming_asr (sesi terpisah)")
    ap.add_argument("--intent")
    ap.add_argument("--noisy-log")
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--worst", type=int, default=10)
    ap.add_argument("--tag", default="")
    ap.add_argument("--ids", nargs="+", help="batasi semua tabel ASR/intent ke id ini (spasi atau koma)")
    ap.add_argument("--compare-offline-same-ids", action="store_true",
                    help="tulis asr_metrics_same_ids.csv: offline dibatasi ke id x kondisi x model streaming")
    args = ap.parse_args()
    out_dir = Path(args.results_dir)

    inputs = {"offline": list(args.offline)}
    if args.streaming:
        inputs["streaming"] = list(args.streaming)
    if args.intent:
        inputs["intent"] = [args.intent]
    if args.noisy_log:
        inputs["noisy_log"] = [args.noisy_log]
    for k, p in flat_inputs(inputs):
        if not Path(p).is_file():
            raise SystemExit(f"file --{k} tidak ada: {p}")

    frames = [load_asr(p, "offline", args.offline_dataset) for p in inputs["offline"]]
    frames += [load_asr(p, "streaming") for p in inputs.get("streaming", [])]
    asr = pd.concat(frames, ignore_index=True)
    datasets = sorted(set(asr["dataset"]))
    if len(datasets) > 1 and not args.allow_mixed:
        per_in = {p: sorted(set(f["dataset"])) for p, f in zip(flat_inputs(inputs)[: len(frames)], frames, strict=True)}
        raise SystemExit(f"dev dan test tercampur dalam satu summary ({', '.join(datasets)}); per input: {per_in}. "
                         "Pisahkan, atau pakai --allow-mixed bila memang disengaja.")
    dataset_label = datasets[0].upper() if len(datasets) == 1 else "MIXED (" + "+".join(datasets) + ") --allow-mixed"
    check_no_duplicates(asr)
    ids = sorted({x for a in (args.ids or []) for x in a.split(",") if x}) or None
    if ids:
        asr = asr[asr["id"].isin(ids)].reset_index(drop=True)
        if asr.empty:
            raise SystemExit(f"--ids {ids}: tidak ada baris ASR yang cocok")
    speakers = sorted(asr["speaker"].unique())

    am = asr_metrics(asr)
    pu = per_utt(asr)
    tm = timing(asr)
    wt = worst(pu, args.worst)
    sc, hc = status_counts(asr), hallucination_counts(pu)
    fws = final_wait_sensitivity(asr)
    fp, rv = first_partial_table(asr), run_variation(asr)
    outs = {"asr_metrics": am, "per_utt_errors": pu, "timing": tm, "worst_errors": wt,
            "status_counts": sc, "hallucination_counts": hc}
    if not fws.empty:
        outs["final_wait_sensitivity"] = fws
    if not fp.empty:
        outs["first_partial"] = fp
    if not rv.empty:
        outs["run_variation"] = rv
    sm = None
    if args.compare_offline_same_ids:
        if sc.empty:
            raise SystemExit("--compare-offline-same-ids butuh --streaming")
        sm = asr_metrics(same_ids_frame(asr))
        outs["asr_metrics_same_ids"] = sm
    im = th = None
    intent_note = None
    if args.intent:
        it = load_intent(args.intent)
        if ids:
            it = it[it["id"].isin(ids)].reset_index(drop=True)
        it, intent_note = attach_preset(it, asr)
        ids_ds = sorted(set(it["dataset"]) - {"-"})
        if len(set(ids_ds) | set(datasets)) > 1 and not args.allow_mixed:
            raise SystemExit(f"dataset intent ({ids_ds}) berbeda dari ASR ({datasets}); pakai --allow-mixed bila disengaja")
        im, th = intent_metrics(it), intent_threshold(it)
        outs.update({"intent_metrics": im, "intent_threshold": th})
    nz = None
    if args.noisy_log:
        nz = noisy_snr(args.noisy_log)
        outs["noisy_snr"] = nz

    run_meta = {
        "script": "eval_cs/summarize.py", "jiwer_version": JIWER_VERSION, "p95_method": P95_METHOD,
        "inputs": {k: [{"path": str(Path(p)), "sha256": common.sha256_file(p), "meta": input_meta(p)}
                       for p in ps] for k, ps in inputs.items()},
        "worst_n": args.worst, "tag": args.tag, "speakers": speakers, "ids_filter": ids,
        "compare_offline_same_ids": args.compare_offline_same_ids,
        "dataset": datasets, "dataset_label": dataset_label, "offline_dataset_default": args.offline_dataset,
        "allow_mixed": args.allow_mixed, "intent_preset_note": intent_note,
        "thresholds": THRESHOLDS,
    }
    for name, df in outs.items():
        common.write_results(df, out_dir / f"{name}.csv", meta=run_meta,
                             cpu_threads="n/a (summarize: no inference)")

    # ---- markdown
    L = [f"# Ringkasan evaluasi eval_cs{' - ' + args.tag if args.tag else ''}", "",
         "_File ini DIHASILKAN otomatis oleh `eval_cs/summarize.py`; semua angka dihitung dari file input._", ""]
    L += [f"> **DATASET: {dataset_label}**. {DATASET_NOTE}", ""]
    if datasets == ["dev"] and speakers != ["spk01"]:
        L += [f"> PERHATIAN: dataset dev seharusnya hanya spk01, input memuat {', '.join(speakers)}.", ""]
    if datasets == ["test"] and "spk01" in speakers:
        L += ["> PERHATIAN: dataset test seharusnya spk02-05, input memuat spk01.", ""]
    if len(speakers) == 1:
        L += [f"> **UJI PIPELINE {speakers[0]} — bukan hasil akhir** (hanya {len(speakers)} pembicara).", ""]
    L += [f"Pembicara: {', '.join(speakers)} (n={len(speakers)}). jiwer {JIWER_VERSION}; "
          f"p95 = numpy.percentile metode `{P95_METHOD}`.", "", "## Input", ""]
    labels = {"offline": "offline_asr", "streaming": "streaming_asr", "intent": "intent_predictions",
              "noisy_log": "noisy_mix"}
    for k, ps in inputs.items():
        for i, p in enumerate(ps):
            L.append(meta_block(labels[k] + (f" [{i + 1}/{len(ps)}]" if len(ps) > 1 else ""), p))
    L += ["", "## Catatan metodologi", "",
          "- WER/CER korpus (jumlah S/D/I/H atas semua kalimat), dihitung atas `ref_norm` vs `hyp_norm` "
          "(EnglishTextNormalizer Whisper).",
          "- Baris streaming dengan status != ok TIDAK dikeluarkan dari WER (hipotesis apa adanya); "
          "jumlahnya ada di `n_status_not_ok`.",
          "- Heuristik hallucination: kata hyp > 2x kata ref atau I >= 3. Heuristik digit-split: ref punya angka "
          ">= 4 digit yang tidak muncul utuh di hyp dan hyp punya >= 3 token digit/kata angka berurutan.",
          "- Ambang confidence intent TIDAK dipilih otomatis; pemilihan ambang diserahkan kepada mahasiswa."]
    L += data_notes(asr)
    if ids:
        L.append(f"- Filter --ids aktif: {', '.join(ids)} (semua tabel ASR/intent dibatasi ke id ini).")
    if intent_note:
        L.append(f"- Preset di tabel intent: {intent_note}.")
    L += ["", "### Mode daya, charger, cpu_threads (dari meta tiap input)", "", *meta_modes(inputs), ""]
    L += ["## ASR: WER/CER", "", md_table(am, ["mode", "preset", "run_index", "model", "condition", "group_scope", "n_utts",
                                              "n_ref_words", "WER", "CER", "S", "D", "I", "H",
                                              "S_rate", "D_rate", "I_rate", "n_empty_hyp", "n_status_not_ok"])]
    if sm is not None:
        L += ["## ASR: streaming vs offline pada id yang sama", "",
              "Mode `offline_same_ids` = offline dibatasi ke (speaker,id) x kondisi x model tiap grup streaming; "
              "kolom preset = preset streaming pasangannya.", "",
              md_table(sm, ["mode", "preset", "run_index", "model", "condition", "group_scope", "n_utts", "n_ref_words",
                            "WER", "CER", "S", "D", "I", "n_status_not_ok"]), ""]
    L += ["## Timing", "", md_table(tm[tm["mode"] == "offline"].dropna(axis=1, how="all")), "",
          md_table(tm[tm["mode"] == "streaming"].dropna(axis=1, how="all")), "",
          "## Status streaming", "", md_table(sc), "",
          *(["## Sensitivitas final_wait_s (tanpa run ulang)", "",
             "Tercover = t_cover - t_endpoint <= final_wait_s; WER atas hyp_cover_norm baris tercover saja.", "",
             md_table(fws), ""] if not fws.empty else []),
          *(["## First partial sebelum akhir ucapan sebenarnya", "",
             "Pecahan utterance dengan `t_first_partial_s` < `speech_end_true_s`. Dasar waktu: t_first_partial_s = "
             "waktu pesan bertulis pertama dikurangi waktu chunk audio pertama terkirim (streaming_client/session.py "
             "feed); speech_end_true_s = detik akhir ucapan dalam WAV dari sampel 0 (eval_streaming.speech_end_true_s). "
             "Chunk dikirim real time (chunk k pada t0 + k*chunk_ms, replay.py), jadi keduanya terukur dari awal aliran "
             "(selisih t0 vs t_first_audio hanya waktu kirim satu chunk). Penyebut = n_valid (kedua nilai ada); "
             "`frac_before_of_all_utts` memakai semua utterance.", "", md_table(fp), ""] if not fp.empty else []),
          *(["## Variasi antar run (preset dengan >1 run_index)", "",
             "Semua kondisi digabung per run; latency = t_final_after_speech_end_s (hanya status ok). Baris "
             "`abs_diff_max_min` = maks - min antar run (selisih mutlak bila 2 run).", "", md_table(rv), ""]
            if not rv.empty else []),
          "## Hallucination flag per mode x preset x model x kondisi", "", md_table(hc), ""]
    if im is not None:
        L += ["## Intent: akurasi", "", md_table(im), "", "## Intent: ambang confidence (ASR, kondisi clean)", "",
              "Pemilihan ambang diserahkan kepada mahasiswa; tabel hanya menunjukkan coverage vs akurasi.", "",
              md_table(th), ""]
    L += [f"## Kesalahan terburuk (top {args.worst} per mode x preset x model)", "",
          md_table(wt, ["mode", "preset", "run_index", "model", "rank", "condition", "id", "utt_WER", "S", "D", "I",
                        "ref_norm", "hyp_norm"]), ""]
    flags = pu[pu["flag_hallucination"] | pu["flag_digit_split"]]
    L += ["## Flag heuristik (per_utt_errors.csv)", "",
          f"n_flag_hallucination = {int(pu['flag_hallucination'].sum())}; "
          f"n_flag_digit_split = {int(pu['flag_digit_split'].sum())} dari {len(pu)} baris.", "",
          md_table(flags, ["mode", "preset", "run_index", "model", "condition", "id", "utt_WER", "flag_hallucination",
                           "flag_digit_split", "ref_norm", "hyp_norm"]), ""]
    if nz is not None:
        L += ["## SNR noisy (active-frame)", "", md_table(nz), ""]
    (out_dir / "summary.md").write_text("\n".join(L), encoding="utf-8")
    print(f"Tulis {len(outs)} CSV + summary.md -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
