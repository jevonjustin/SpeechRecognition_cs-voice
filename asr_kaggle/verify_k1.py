"""Verify K1 output against the friend's run (layers L1-L6).

Stdlib only. Usage:
    python asr_kaggle/verify_k1.py <k1_output_dir> <friend_reports_dir> [--out result.json]

<k1_output_dir> is the folder downloaded with `kaggle kernels output` (contains asr_data/).
<friend_reports_dir> is english-live-asr_SpeechRecogAOL/reports (read only).
Exit code 0 only if all mandatory layers (L1, L2, L2b, L4) pass.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

SPLITS = ("train", "validation", "test")
SOURCES = ("fleurs", "ami")
REJECTED_ID_RUN_LAMA = "ami:AMI_TS3007c_H02_MTD026UID_0242036_0242191"
PREPARATION_KEY_RUN_LAMA = "a11c11db91a78156ac726ff0e88e5d56e61e72ad4fecbb06c6b755b685a5b593"
ESTIMATED_HOURS_RUN_LAMA_6DP = 20.000342


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def rows_digest(rows):
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest()


class Checker:
    def __init__(self):
        self.results = []

    def check(self, layer, name, ours, theirs, mandatory=True):
        ok = ours == theirs
        self.results.append({"layer": layer, "check": name, "ok": ok, "mandatory": mandatory,
                             "k1": ours, "run_lama": theirs})
        flag = "OK  " if ok else ("FAIL" if mandatory else "DIFF")
        print(f"[{flag}] {layer:4s} {name}: k1={ours!r} run_lama={theirs!r}")
        return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("k1_dir")
    parser.add_argument("friend_reports")
    parser.add_argument("--out")
    args = parser.parse_args()

    roots = list(Path(args.k1_dir).rglob("download_audit.json"))
    if len(roots) != 1:
        sys.exit(f"Expected exactly one download_audit.json, found {len(roots)}")
    root = roots[0].parents[3]  # .../asr_data
    audits = root / "datasets/audits/download_v1"
    manifests = root / "datasets/manifests/download_v1"
    prepared = root / "datasets/manifests/prepared_v1"
    reports_k1 = root / "reports_k1"
    friend = Path(args.friend_reports)

    ours_dl = load(audits / "download_audit.json")
    theirs_dl = load(friend / "download_audit_copy.json")
    ours_pp = load(reports_k1 / "preprocessing_audit.json")
    theirs_pp = load(friend / "preprocessing_audit.json")
    c = Checker()

    # L1
    c.check("L1", "config_hash", ours_dl["config_hash"], theirs_dl["config_hash"])
    c.check("L1", "download_config.json digest == config_hash",
            hashlib.sha256(json.dumps(load(manifests / "download_config.json"), sort_keys=True,
                                      ensure_ascii=False, allow_nan=False).encode()).hexdigest(),
            ours_dl["config_hash"])

    # L2
    for key in ("status", "ami_train_target_hours", "ami_train_actual_hours",
                "ami_train_target_shortfall_s", "n_rejected", "pcm_cross_split_duplicates"):
        c.check("L2", key, ours_dl[key], theirs_dl[key])
    theirs_rows = {(r["source"], r["split"]): r for r in theirs_dl["summary"]}
    ours_rows = {(r["source"], r["split"]): r for r in ours_dl["summary"]}
    c.check("L2", "summary keys", sorted(ours_rows), sorted(theirs_rows))
    for key in sorted(theirs_rows):
        for field in ("n_source", "n_selected", "n_saved", "n_rejected", "hours_saved",
                      "n_meetings", "n_speakers_known"):
            c.check("L2", f"{key[0]}/{key[1]} {field}", ours_rows[key][field], theirs_rows[key][field])

    # L2b
    rejections = load(prepared / "download_rejections.json")
    c.check("L2b", "download rejected ids", sorted(r["example_id"] for r in rejections), [REJECTED_ID_RUN_LAMA])

    # L3 (not mandatory: depends on pyarrow/zstd byte layout)
    for key in sorted(theirs_rows):
        c.check("L3", f"{key[0]}/{key[1]} shard bytes", round(ours_rows[key]["drive_gib"] * 2**30),
                round(theirs_rows[key]["drive_gib"] * 2**30), mandatory=False)

    # L4
    theirs_pp_rows = {(r["source"], r["split"]): r for r in theirs_pp["summary"]}
    ours_pp_rows = {(r["source"], r["split"]): r for r in ours_pp["summary"]}
    c.check("L4", "summary keys", sorted(ours_pp_rows), sorted(theirs_pp_rows))
    for key in sorted(theirs_pp_rows):
        for field in ("n_kept", "hours_kept", "n_excluded", "low_level_flags"):
            c.check("L4", f"{key[0]}/{key[1]} {field}", ours_pp_rows[key][field], theirs_pp_rows[key][field])
    for key in ("status", "ready_for_training", "n_excluded", "tag_counts_preserved",
                "cross_split_duplicate_hashes"):
        c.check("L4", key, ours_pp[key], theirs_pp[key])

    # Independent recomputation from the downloaded frozen manifests.
    frozen = {s: read_jsonl(prepared / f"{s}.jsonl") for s in SPLITS}
    c.check("L4", "recomputed counts", {s: len(frozen[s]) for s in SPLITS},
            {"train": 30033, "validation": 13491, "test": 13290})
    for s in SPLITS:
        for src in SOURCES:
            rows = [r for r in frozen[s] if r["source"] == src]
            c.check("L4", f"recomputed {src}/{s} n_kept", len(rows), theirs_pp_rows[(src, s)]["n_kept"])
            c.check("L4", f"recomputed {src}/{s} hours_kept",
                    sum(r["duration_s"] for r in rows) / 3600, theirs_pp_rows[(src, s)]["hours_kept"])
            c.check("L4", f"recomputed {src}/{s} split field", {r["split"] for r in rows}, {s})
    ids = [r["example_id"] for s in SPLITS for r in frozen[s]]
    c.check("L4", "example_id unique across splits", len(ids), len(set(ids)))
    meetings = {s: {r["meeting_id"] for r in frozen[s] if r["source"] == "ami" and r.get("meeting_id")}
                for s in SPLITS}
    c.check("L4", "AMI meeting overlap between splits",
            [sorted(meetings[a] & meetings[b]) for a, b in
             (("train", "validation"), ("train", "test"), ("validation", "test"))], [[], [], []])
    pcm_splits = {}
    for s in SPLITS:
        for r in frozen[s]:
            pcm_splits.setdefault(r["pcm_sha256"], set()).add(s)
    c.check("L4", "cross-split PCM duplicates", sum(len(v) > 1 for v in pcm_splits.values()), 0)

    # L5
    c.check("L5", "preparation_key", ours_pp["preparation_key"], PREPARATION_KEY_RUN_LAMA, mandatory=False)

    # L6
    for s in SPLITS:
        recomputed = sha256_file(prepared / f"{s}.jsonl")
        c.check("L6", f"{s} file sha256 == K1 audit", recomputed, ours_pp["manifest_sha256"][s])
        c.check("L6", f"{s} manifest_sha256 vs run lama", recomputed, theirs_pp["manifest_sha256"][s],
                mandatory=False)

    # Fallback id-level hash (recomputed here, compared with what K1 wrote).
    extra = load(reports_k1 / "k1_extra_hashes.json")
    id_rows = {s: sorted((r["split"], r["example_id"], r["pcm_sha256"], r["text_train"]) for r in frozen[s])
               for s in SPLITS}
    c.check("L6b", "id_level_sha256 recomputed == K1",
            rows_digest(sorted(row for s in SPLITS for row in id_rows[s])), extra["id_level_sha256"])

    selection = load(manifests / "selection_ami_train.json")
    c.check("L2", "selection estimated_hours (6 dp)", round(selection["estimated_hours"], 6),
            ESTIMATED_HOURS_RUN_LAMA_6DP)
    c.check("L2", "selection n rows", len(selection["rows"]), 27438)

    mandatory_failed = [r for r in c.results if r["mandatory"] and not r["ok"]]
    optional_diff = [r for r in c.results if not r["mandatory"] and not r["ok"]]
    summary = {"n_checks": len(c.results), "mandatory_failed": len(mandatory_failed),
               "optional_diff": len(optional_diff), "results": c.results}
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2, default=sorted), encoding="utf-8")
    sys.exit(1 if mandatory_failed else 0)


if __name__ == "__main__":
    main()
