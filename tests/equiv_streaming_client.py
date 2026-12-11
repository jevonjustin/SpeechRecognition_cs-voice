"""Bukti identik: streaming_client.TurnSession lama (commit sebelum perbaikan multi-giliran) vs sekarang, pada pesan
server DEV spk01 yang terekam (eval_cs/results/dev_spk01/streaming_messages*.jsonl, satu ucapan per koneksi; hasil evaluasi lokal,
tidak dipublikasikan).

Jalankan di eval_cs/.venv-eval (VAD silero dari faster_whisper, sama dengan evaluasi):
    eval_cs/.venv-eval/Scripts/python.exe tests/equiv_streaming_client.py [--ref 9a6aaad] [--out hasil.json]

Simulasi deterministik (jam palsu, websocket palsu): WAV spk01 di-feed per chunk 100 ms pada t = k*0,1 s seperti
streaming_client.replay_wave (termasuk hening ekor), pesan terekam dikirim ke _on_message tepat pada waktu
kedatangannya (relatif t0). Kedua versi menerima masukan yang SAMA PERSIS; dibandingkan semua field Turn.info()
(kecuali window_floor_s, field baru) dan frame teks yang dikirim ke server (harus tidak ada).
Dua lintasan untuk versi baru: (a) pesan apa adanya (server lama, tanpa window_start_s) dan (b) pesan ditambah
window_start_s (server baru, sehingga jalur dukungan turn_boundary aktif).
Teks final simulasi juga dibandingkan dengan teks final yang terekam di evaluasi (pemeriksaan kewajaran simulasi).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval_cs"))

import numpy as np

import streaming_client  # noqa: F401  (paket harus ada sebelum memuat versi lama sebagai submodul)
from streaming_client import session as new_session

DEV = ROOT / "eval_cs" / "results" / "dev_spk01"
CHUNK = 1600


def load_ref_session(ref: str):
    src = subprocess.run(["git", "show", f"{ref}:streaming_client/session.py"], cwd=str(ROOT), capture_output=True,
                         text=True, encoding="utf-8", check=True).stdout
    path = Path(tempfile.mkdtemp()) / f"session_{ref}.py"
    path.write_text(src, encoding="utf-8")
    name = f"streaming_client._session_{ref}"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class FakeWS:
    def __init__(self):
        self.text_frames: list[str] = []
        self.n_binary = 0

    def send_binary(self, _b):
        self.n_binary += 1

    def send(self, s):
        self.text_frames.append(s)


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def simulate(mod, wave: np.ndarray, msgs: list[dict], vad) -> tuple[list[dict], list[str]]:
    clock = Clock()
    s = mod.TurnSession("ws://sim", vad=vad, clock=clock)
    vad.reset()
    s._ws = FakeWS()
    n_wav = max(1, -(-len(wave) // CHUNK))
    n_tail = round((s.endpoint_silence_s + s.final_wait_s + 0.5) * 10)
    zeros = np.zeros(CHUNK, dtype="<f4")
    mi = 0

    def deliver(upto: float):
        nonlocal mi
        while mi < len(msgs) and msgs[mi]["t"] <= upto + 1e-9:
            clock.t = msgs[mi]["t"]
            s._on_message(clock.t, msgs[mi]["msg"])
            mi += 1

    for k in range(n_wav + n_tail):
        tk = k * 0.1
        deliver(tk)
        clock.t = tk
        if k < n_wav:
            s.feed(wave[k * CHUNK:(k + 1) * CHUNK])
        else:
            s.feed(zeros)
            if not s.pending() and s.turns:
                break
    tk = (k + 1) * 0.1
    clock.t = tk
    s.finish()
    deliver(float("inf"))
    clock.t = max(clock.t, tk) + s.final_wait_s + 1.0
    s.poll()
    infos = []
    for t in s.turns:
        d = t.info()
        d.pop("window_floor_s", None)
        infos.append(d)
    return infos, s._ws.text_frames


def main(argv=None) -> int:
    import common

    from streaming_client.vad import SileroWindowVAD

    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="9a6aaad", help="commit versi lama streaming_client/session.py")
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)
    old = load_ref_session(args.ref)
    vad = SileroWindowVAD()
    recs = []
    for f in sorted(DEV.glob("streaming_messages*.jsonl")):
        recs += [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
    if args.limit:
        recs = recs[: args.limit]
    waves: dict[str, np.ndarray] = {}
    res = {"ref": args.ref, "n": 0, "identical": 0, "different": [], "text_frames_sent": 0,
           "sim_vs_recorded_text_equal": 0, "sim_vs_recorded_text_diff": [], "multi_turn_records": 0}
    for r in recs:
        key = r["id"]
        if key not in waves:
            x, _sr = common.read_wav_float(common.RECORDINGS / r["speaker"] / f"{key}.wav")
            waves[key] = (x.mean(axis=1) if x.ndim > 1 else x).astype("<f4")
        a, fa = simulate(old, waves[key], r["messages"], vad)
        b, fb = simulate(new_session, waves[key], r["messages"], vad)
        msgs_ws = [{"t": x["t"], "msg": ({**x["msg"], "window_start_s": 0.0} if "segments" in x["msg"] else x["msg"])}
                   for x in r["messages"]]
        c, fc = simulate(new_session, waves[key], msgs_ws, vad)
        res["n"] += 1
        res["text_frames_sent"] += len(fa) + len(fb) + len(fc)
        res["multi_turn_records"] += int(len(b) > 1)
        tag = f"{r['model']}/{r['preset']}/run{r['run_index']}/{key}"
        if a == b == c and not fa and not fb and not fc:
            res["identical"] += 1
        else:
            res["different"].append(tag)
        rec_text = " ".join(t["text"] for t in r["turns"] if t["text"]).strip()
        sim_text = " ".join(t["text"] for t in b if t["text"]).strip()
        if rec_text == sim_text:
            res["sim_vs_recorded_text_equal"] += 1
        else:
            res["sim_vs_recorded_text_diff"].append({"rec": tag, "recorded": rec_text, "simulated": sim_text})
    print(json.dumps({k: (v if not isinstance(v, list) else len(v)) for k, v in res.items()}, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0 if res["identical"] == res["n"] and res["text_frames_sent"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
