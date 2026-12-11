"""Ringkas log sesi aplikasi (logs/sessions/<tag>.jsonl): per giliran teks final, status, latency, dan (Tahap B)
text_norm, intent, confidence, top-3, id template, echo nomor, waktu inference, total waktu respons.
Log mode uji teks (<tag>_text.jsonl) juga bisa diringkas.

    eval_cs/.venv-eval/Scripts/python.exe -m app.logsummary logs/sessions/<tag>.jsonl [--eval-def] [--json out.json]

--eval-def: untuk replay rekaman eval_cs/recordings/<spk>/<id>.wav, tambahkan juga latency dengan definisi
eval_streaming (partial pertama sejak chunk pertama; final sejak akhir ucapan "benar" make_noisy.active_mask)
sebagai pembanding. Uji fungsi, bukan hasil eksperimen.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPLY_KEYS = ("text_norm", "intent", "confidence", "top3", "fallback", "template_id", "number", "number_echoed",
              "inference_ms", "intent_wait_ms", "final_s", "total_response_s", "reply")


def speech_end_true(wav: Path) -> float | None:
    sys.path.insert(0, str(ROOT / "eval_cs"))
    import common
    import make_noisy
    import numpy as np

    x, sr = common.read_wav_float(wav)
    if x.ndim > 1:
        x = x.mean(axis=1)
    mask, *_ = make_noisy.active_mask(x, sr, 30.0, 10.0, 10.0, 15.0, 40.0, 5, 10)  # sama dengan eval_streaming
    idx = np.flatnonzero(mask)
    return float((idx[-1] + 1) / sr) if len(idx) else None


def fmt(x, n=3):
    return "-" if x is None else f"{x:.{n}f}"


def reply_cols(rp: dict | None) -> dict:
    if not rp:
        return {"reply_present": False}
    return {"reply_present": True, **{f"r_{k}": rp.get(k) for k in REPLY_KEYS}}


def print_reply(r: dict) -> None:
    if not r.get("reply_present"):
        print("  balasan: - (tidak ada event reply)")
        return
    top3 = ", ".join(f"{x['intent']} {x['confidence']:.3f}" for x in (r["r_top3"] or [])) or "-"
    conf = "-" if r["r_confidence"] is None else f"{r['r_confidence']:.3f}"
    print(f"  text_norm: {r['r_text_norm']}")
    print(f"  intent {r['r_intent']} conf {conf} | top-3 {top3}")
    print(f"  template {r['r_template_id']} | fallback {r['r_fallback']} | nomor {r['r_number']} "
          f"di-echo={r['r_number_echoed']}")
    print(f"  inference {fmt(r['r_inference_ms'], 1)} ms | antre {fmt(r['r_intent_wait_ms'], 1)} ms | "
          f"total respons {fmt(r['r_total_response_s'])} s (akhir ucapan -> balasan)")
    print(f"  balasan: {r['r_reply']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--eval-def", action="store_true")
    ap.add_argument("--json", default=None, help="tulis ringkasan JSON")
    args = ap.parse_args(argv)
    evs = [json.loads(line) for line in Path(args.log).read_text(encoding="utf-8").splitlines() if line.strip()]
    cfg = next((e for e in evs if e["type"] == "config"), {})
    icfg = cfg.get("intent") or {}
    print(f"model={cfg.get('model')} preset={cfg.get('preset')} T={cfg.get('endpoint_silence_s')} "
          f"final_wait={cfg.get('final_wait_s')} git={cfg.get('versions', {}).get('git_commit', '')[:7]} "
          f"ambang={icfg.get('threshold')} echo_number={icfg.get('echo_number')}")
    loaded = next((e for e in evs if e["type"] == "intent_loaded"), None)
    if loaded:
        print(f"RoBERTa: muat {loaded.get('load_s')} s + warm-up {loaded.get('warmup_s')} s "
              f"(total {loaded.get('load_total_s')} s), threads {loaded.get('threads')}")
    replies = {(e.get("session"), e.get("turn")): e["reply"] for e in evs if e["type"] == "reply"}
    rows = []
    first_partial_evt = {}
    for e in evs:
        if e["type"] == "partial" and (e["session"], e["turn"]) not in first_partial_evt:
            first_partial_evt[(e["session"], e["turn"])] = e
    for e in evs:
        if e["type"] != "session_stop":
            continue
        src = e.get("source", {})
        wav = Path(src["path"]) if src.get("kind") == "wav" else None
        se_true = speech_end_true(wav) if (args.eval_def and wav is not None) else None
        for t in e.get("turns", []):
            L = t.get("latency", {})
            fp = first_partial_evt.get((e["session"], t["index"]), {})
            row = {"session": e["session"], "source": wav.name if wav else "mic", "turn": t["index"],
                   "status": t["status"], "text": t["text"], "speech_start_s": t["speech_start_s"],
                   "speech_end_s": t["speech_end_s"], "first_partial_text": fp.get("text"),
                   "first_partial_t_rel": fp.get("t_rel"), **L,
                   **reply_cols(t.get("reply") or replies.get((e["session"], t["index"])))}
            if se_true is not None and t.get("t_audio0") is not None:
                a0 = t["t_audio0"]
                row["evaldef_speech_end_true_s"] = round(se_true, 3)
                row["evaldef_first_partial_s"] = (round(t["t_first_partial"] - a0, 3)
                                                  if t.get("t_first_partial") is not None else None)
                row["evaldef_final_s"] = (round(t["t_final"] - (a0 + se_true), 3)
                                          if t.get("t_final") is not None else None)
            rows.append(row)
    if not rows:  # mode uji teks: hanya event reply
        for (_s, turn), rp in sorted(replies.items(), key=lambda kv: kv[0][1]):
            rows.append({"session": None, "source": "text", "turn": turn, "status": "-",
                         "text": rp.get("text_final"), **reply_cols(rp)})
    for r in rows:
        if r["source"] == "text":
            print(f"\n[teks baris {r['turn']}] {r['text']}")
            print_reply(r)
            continue
        print(f"\n[sesi {r['session']} {r['source']} giliran {r['turn']}] status={r['status']}  "
              f"ucapan {fmt(r['speech_start_s'], 2)}-{fmt(r['speech_end_s'], 2)} s")
        print(f"  final : {r['text']}")
        print(f"  partial pertama (teks): {(r['first_partial_text'] or '')[:100]}")
        print(f"  partial pertama {fmt(r.get('first_partial_s'))} s dari awal ucapan; sebelum akhir ucapan="
              f"{r.get('first_partial_before_end')}; final {fmt(r.get('final_s'))} s dari akhir ucapan "
              f"(endpoint {fmt(r.get('endpoint_delay_s'))} s)")
        if "evaldef_final_s" in r:
            print(f"  [def. eval] partial pertama {fmt(r['evaldef_first_partial_s'])} s dari chunk pertama; final "
                  f"{fmt(r['evaldef_final_s'])} s dari akhir ucapan active_mask ({fmt(r['evaldef_speech_end_true_s'])} s)")
        print_reply(r)
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
