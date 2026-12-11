"""Mode uji teks (tanpa mic, server ASR, atau browser): satu kalimat per baris -> intent + balasan.

    eval_cs/.venv-eval/Scripts/python.exe -m app.run --text-file kalimat.txt [--confidence-threshold 0.5]
        [--no-echo-number] [--text-out hasil.json]

Baris kosong dan baris berawalan '#' dilewati. Log: logs/sessions/<ts>_text.jsonl (event intent_loaded, reply).
Uji fungsi, bukan hasil eksperimen.
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path


def run_text(args) -> int:
    from .backend import _versions, make_intent_service
    from .engine import EventBus
    from .proc import ROOT

    t_app0 = time.perf_counter()
    path = Path(args.text_file)
    if not path.is_file():
        print(f"ERROR: --text-file tidak ada: {path}", flush=True)
        return 2
    lines = [x.strip() for x in path.read_text(encoding="utf-8-sig").splitlines()]
    lines = [x for x in lines if x and not x.startswith("#")]
    intent = make_intent_service(args)
    if intent is None:
        return 2
    tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    logs = Path(args.log_dir) if args.log_dir else ROOT / "logs"
    session_log = logs / "sessions" / f"{tag}_text.jsonl"
    bus = EventBus(session_log, t_app0)
    try:
        bus.log({"type": "app_start", "mode": "text", "tag": tag, "args": vars(args), "text_file": str(path),
                 "n_lines": len(lines)})
        bus.log({"type": "config", "mode": "text", "intent": intent.config(), "versions": _versions(ROOT)})
        intent.load()
        if intent.error:
            bus.log({"type": "intent_load_error", "error": intent.error})
            print(f"ERROR: model intent gagal dimuat: {intent.error}", flush=True)
            return 1
        bus.log({"type": "intent_loaded", **intent.load_info})
        il = intent.load_info
        print(f"[text] log: {session_log}")
        print(f"[text] RoBERTa dimuat {il['load_s']:.2f} s + warm-up {il['warmup_s']:.2f} s; ambang "
              f"{intent.threshold}; echo-number {'ON' if intent.echo_number else 'OFF'}; {len(lines)} kalimat\n")
        out = []
        for i, text in enumerate(lines, 1):
            r = intent.respond(text)
            r["line"] = i
            out.append(r)
            bus.log({"type": "reply", "session": None, "turn": i, "source": "text", "reply": r})
            top3 = ", ".join(f"{x['intent']} {x['confidence']:.3f}" for x in (r["top3"] or []))
            conf = "-" if r["confidence"] is None else f"{r['confidence']:.3f}"
            inf = "-" if r["inference_ms"] is None else f"{r['inference_ms']:.1f} ms"
            print(f"[{i}] {text}")
            print(f"    text_norm : {r['text_norm']}")
            print(f"    intent    : {r['intent']}  conf {conf}  fallback {r['fallback']}  inference {inf}")
            print(f"    top-3     : {top3 or '-'}")
            print(f"    template  : {r['template_id']}  number {r['number']}  echoed {r['number_echoed']}")
            print(f"    reply     : {r['reply']}\n")
        if args.text_out:
            Path(args.text_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.text_out).write_text(json.dumps({"load_info": il, "config": intent.config(),
                                                       "session_log": str(session_log), "results": out},
                                                      indent=1, ensure_ascii=False), encoding="utf-8")
        return 0
    finally:
        bus.close()
