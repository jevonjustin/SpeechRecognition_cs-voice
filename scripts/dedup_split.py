"""Fase 1: dedup exact (text_norm), split stratified 80/10/10, ukur leakage/token/placeholder/baseline.

Semua angka berasal dari eksekusi dan ditulis ke <out>/results.json.
Definisi normalize(), TF-IDF, leak(), baseline sama dengan notebooks/build_notebook.py.
"""

import argparse
import hashlib
import json
import platform
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
CSV = (
    ROOT
    / "Datasets"
    / "Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
)
SPLITS = ROOT / "splits"
AUDIT_JSON = (
    ROOT / ".orkestrasi" / "logs" / "T3" / "audit_output" / "audit_results.json"
)
EXPECTED_AFTER = 26872 - 2888
COLS = ["flags", "instruction", "category", "intent", "response"]
PH_RE = re.compile(r"\{\{\s*(.*?)\s*\}\}")
CAND_LEN = (16, 24, 32, 40, 48, 64, 128)

R = {"seed": SEED}


def normalize(s):
    s = s.lower()
    s = re.sub(r"[^\w\s]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def jdefault(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def save_json(out):
    with open(out / "results.json", "w", encoding="utf-8") as f:
        json.dump(R, f, indent=2, ensure_ascii=False, default=jdefault)


def stats(s):
    s = np.asarray(s)
    return {
        "min": s.min(),
        "mean": s.mean(),
        "median": np.median(s),
        "p95": np.percentile(s, 95),
        "p99": np.percentile(s, 99),
        "max": s.max(),
    }


def audit_ref():
    if AUDIT_JSON.exists():
        with open(AUDIT_JSON, encoding="utf-8") as f:
            return json.load(f)
    return None


def leak(vec, XtrT, norm_q):
    Xq = vec.transform(norm_q).tocsr()
    mx = np.zeros(len(norm_q))
    for s in range(0, len(norm_q), 500):
        mx[s : s + 500] = (Xq[s : s + 500] @ XtrT).toarray().max(axis=1)
    out = {"n": len(norm_q)}
    for t in (0.9, 0.8, 0.7):
        out[f"pct_max_sim_ge_{t}"] = float((mx >= t).mean() * 100)
    out["n_ge_0.9"] = int((mx >= 0.9).sum())
    return out


def tok_lengths(tok, texts):
    ws = np.array([len(x) for x in tok(texts, add_special_tokens=True)["input_ids"]])
    ns = np.array([len(x) for x in tok(texts, add_special_tokens=False)["input_ids"]])
    return ws, ns


def tok_block(with_sp, no_sp):
    d = {"with_special": stats(with_sp), "without_special": stats(no_sp)}
    d["coverage_pct_with_special"] = {
        str(k): float((with_sp <= k).mean() * 100) for k in CAND_LEN
    }
    return d


def ph_report(ins):
    names, occ = {}, {}
    row_has = np.zeros(len(ins), dtype=bool)
    for i, s in enumerate(ins):
        found = PH_RE.findall(s)
        if found:
            row_has[i] = True
        for n in found:
            occ[n] = occ.get(n, 0) + 1
        for n in set(found):
            names[n] = names.get(n, 0) + 1
    tab = pd.DataFrame(
        {"rows": pd.Series(names), "occurrences": pd.Series(occ)}
    ).sort_values("rows", ascending=False)
    tab.index.name = "placeholder"
    return row_has, tab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)

    data_sha = sha256_of(CSV)
    R["data"] = {"file": CSV.name, "sha256": data_sha}
    full = pd.read_csv(CSV, keep_default_na=False)
    assert list(full.columns) == COLS, list(full.columns)
    full["text_norm"] = full["instruction"].map(normalize)

    # 1 dedup
    df = full.drop_duplicates("text_norm", keep="first").reset_index(drop=True)
    before = full["intent"].value_counts()
    after = df["intent"].value_counts()
    per_int = pd.DataFrame({"before": before, "after": after.reindex(before.index)})
    per_int["removed"] = per_int["before"] - per_int["after"]
    per_int.index.name = "intent"
    per_int.to_csv(out / "dedup_per_intent.csv")
    multi = int((full.groupby("text_norm")["intent"].nunique() > 1).sum())
    R["dedup"] = {
        "rows_before": len(full),
        "rows_after": len(df),
        "removed": len(full) - len(df),
        "expected_after": EXPECTED_AFTER,
        "gate_pass": len(df) == EXPECTED_AFTER,
        "text_norm_with_multiple_intents": multi,
        "per_intent": per_int.to_dict(orient="index"),
    }
    print("== 1 Dedup ==")
    print(
        f"rows {len(full)} -> {len(df)} (removed {len(full) - len(df)}); "
        f"gate {EXPECTED_AFTER}"
    )
    print(per_int.to_string())
    print("text_norm dengan >1 intent:", multi)
    if len(df) != EXPECTED_AFTER:
        R["dedup"]["gate_failure"] = f"after={len(df)} != {EXPECTED_AFTER}"
        save_json(out)
        print("GATE FAILED", R["dedup"]["gate_failure"])
        sys.exit(3)

    # 2 split
    tr, tmp = train_test_split(
        df, test_size=0.2, stratify=df["intent"], random_state=SEED
    )
    va, te = train_test_split(
        tmp, test_size=0.5, stratify=tmp["intent"], random_state=SEED
    )
    sp = {"train": tr, "val": va, "test": te}
    SPLITS.mkdir(exist_ok=True)
    out_cols = [*COLS, "text_norm"]
    for n, d in sp.items():
        d[out_cols].to_csv(SPLITS / f"{n}.csv", index=False, encoding="utf-8")
    back = {
        n: pd.read_csv(SPLITS / f"{n}.csv", keep_default_na=False, encoding="utf-8")
        for n in sp
    }
    n_int = df["intent"].nunique()
    sizes = {n: len(d) for n, d in sp.items()}
    all_present = {n: d["intent"].nunique() == n_int for n, d in sp.items()}
    overlaps = {}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlaps[f"{a}-{b}"] = len(
            set(back[a]["text_norm"]) & set(back[b]["text_norm"])
        )
    for n in sp:
        assert len(back[n]) == sizes[n], n
        assert list(back[n].columns) == out_cols
    assert all(v == 0 for v in overlaps.values()), overlaps
    assert all(all_present.values())
    split_tab = pd.DataFrame({n: d["intent"].value_counts() for n, d in sp.items()})
    split_tab.index.name = "intent"
    split_tab.to_csv(out / "split_per_intent.csv")
    manifest = {
        "source_file": CSV.name,
        "source_sha256": data_sha,
        "seed": SEED,
        "generator": "scripts/dedup_split.py",
        "rows": sizes,
        "split_sha256": {n: sha256_of(SPLITS / f"{n}.csv") for n in sp},
    }
    with open(SPLITS / "MANIFEST.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    R["split"] = {
        "sizes": sizes,
        "n_intents": n_int,
        "all_intents_in_split": all_present,
        "text_norm_overlap": overlaps,
        "roundtrip_ok": True,
        "per_intent": split_tab.to_dict(orient="index"),
        "manifest": manifest,
    }
    print("\n== 2 Split ==")
    print(sizes, "overlap:", overlaps, "all intents:", all_present)
    print(split_tab.to_string())

    # 3 leakage
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    Xtr = vec.fit_transform(tr["text_norm"]).tocsr()
    XtrT = Xtr.T.tocsc()
    lk = {n: leak(vec, XtrT, sp[n]["text_norm"].to_numpy()) for n in ("val", "test")}
    aud = audit_ref()
    R["leakage"] = {"new": lk}
    if aud:
        R["leakage"]["audit_reference"] = {n: aud["leakage"][n] for n in ("val", "test")}
    print("\n== 3 Residual leakage (max cosine ke train) ==")
    for n in ("val", "test"):
        print(n, "new  :", lk[n])
        if aud:
            print(n, "audit:", R["leakage"]["audit_reference"][n])

    # 4 token length
    from transformers import RobertaTokenizerFast

    # AutoTokenizer gagal offline (config.json tidak ada di cache); tokenizer files ada.
    tok = RobertaTokenizerFast.from_pretrained("roberta-base", local_files_only=True)
    R["tokens"] = {}
    rule = (
        "smallest multiple of 8 >= max token length (with special tokens) of "
        "text_norm across all deduped rows"
    )
    sets = {
        "deduped_text_norm": df["text_norm"],
        "deduped_instruction": df["instruction"],
        "full_instruction_reference": full["instruction"],
    }
    for name, ser in sets.items():
        w, nsp = tok_lengths(tok, ser.tolist())
        R["tokens"][name] = tok_block(w, nsp)
        R["tokens"][name]["n"] = len(ser)
        print(f"\n== 4 Token {name} (n={len(ser)}) ==")
        print(json.dumps(R["tokens"][name], indent=1, default=jdefault))
    mt = R["tokens"]["deduped_text_norm"]["with_special"]["max"]
    mr = R["tokens"]["deduped_instruction"]["with_special"]["max"]
    R["tokens"]["rule"] = rule
    R["tokens"]["recommended_max_length_text_norm"] = int(-(-mt // 8) * 8)
    R["tokens"]["recommended_max_length_raw_instruction"] = int(-(-mr // 8) * 8)
    print("RULE:", rule)
    print(
        "recommended (text_norm):",
        R["tokens"]["recommended_max_length_text_norm"],
        "| (raw instruction):",
        R["tokens"]["recommended_max_length_raw_instruction"],
    )

    # 5 placeholders
    R["placeholders"] = {}
    for name, d in (("deduped", df), ("full", full)):
        has, tab = ph_report(d["instruction"].tolist())
        tab.to_csv(out / f"placeholders_{name}.csv")
        R["placeholders"][name] = {
            "rows_with_placeholder": int(has.sum()),
            "pct": float(has.mean() * 100),
            "unique_names": len(tab),
            "names": tab.to_dict(orient="index"),
        }
        print(
            f"\n== 5 Placeholders {name}: {int(has.sum())} rows "
            f"({has.mean() * 100:.4f}%), {len(tab)} unique =="
        )
        print(tab.to_string())
        if name == "deduped":
            ex = d[has].sample(min(10, int(has.sum())), random_state=SEED)
            exd = ex[["instruction", "intent", "text_norm"]]
            exd.to_csv(out / "placeholder_examples.csv", index=False)
            R["placeholders"]["examples"] = exd.to_dict(orient="records")
            print(exd.to_string())
    R["placeholders"]["per_split_rows"] = {
        n: int(d["instruction"].map(lambda s: bool(PH_RE.search(s))).sum())
        for n, d in sp.items()
    }
    print("per split:", R["placeholders"]["per_split_rows"])

    # 6 baseline
    R["baseline"] = {"new_split": {}}
    print("\n== 6 Baseline ==")
    for variant, col in (
        ("A_raw_instruction", "instruction"),
        ("B_text_norm", "text_norm"),
    ):
        v = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        X = v.fit_transform(tr[col])
        clf = LogisticRegression(max_iter=2000, random_state=SEED).fit(X, tr["intent"])
        res = {}
        for n in ("val", "test"):
            pred = clf.predict(v.transform(sp[n][col]))
            res[n] = {
                "accuracy": accuracy_score(sp[n]["intent"], pred),
                "macro_f1": f1_score(sp[n]["intent"], pred, average="macro"),
            }
            if n == "test":
                rep = pd.DataFrame(
                    classification_report(sp[n]["intent"], pred, output_dict=True)
                ).T
                rep.to_csv(out / f"baseline_{variant}_test_classification_report.csv")
        R["baseline"]["new_split"][variant] = res
        print(variant, res)
    if aud:
        R["baseline"]["audit_reference"] = aud["baseline"]
        print("audit reference:", aud["baseline"])

    # 7 versions
    import tokenizers
    import transformers

    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            cwd=ROOT,
            check=True,
        ).stdout.strip()
    except Exception as e:  # noqa: BLE001
        commit = f"unavailable: {type(e).__name__}"
    R["reproducibility"] = {
        "python": sys.version,
        "platform": platform.platform(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scikit-learn": sklearn.__version__,
        "scipy": scipy.__version__,
        "transformers": transformers.__version__,
        "tokenizers": tokenizers.__version__,
        "seed": SEED,
        "data_sha256": data_sha,
        "run_utc": datetime.now(UTC).isoformat(),
        "git_commit": commit,
    }
    save_json(out)
    print("\n== 7 Reproducibility ==")
    print(json.dumps(R["reproducibility"], indent=1))
    print("wrote", out / "results.json")


if __name__ == "__main__":
    main()
