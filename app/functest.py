"""Uji fungsi headless untuk app.run (BUKAN eksperimen; angka di sini bukan hasil laporan).

  replay   : python -m app.functest replay --model finetuned --wavs a.wav b.wav c.wav
             -> app.run --input-wav ...; Start sekali per file; tunggu Stopped; keluar lewat --exit.
             Tahap B: setiap final harus diikuti intent_start lalu reply (balasan) sebelum Stopped.
  multiturn: python -m app.functest multiturn --model finetuned [--ids cs01 cs09 cs29 cs53] [--gaps 2.0 1.0 5.0]
             -> rekaman spk01 diputar satu per satu (acuan), lalu digabung jadi satu aliran per jeda (hening
             nol di antaranya) dan diputar dalam SATU sesi/koneksi. Cek: jumlah giliran = jumlah rekaman; teks final
             tiap giliran paling mirip (WER) dengan replay tunggalnya sendiri, panjang <= 1,5x, WER <= 0,5;
             partial tiap giliran tidak memuat trigram dari giliran lain; intent per giliran = intent sentences.csv.
             Audio gabungan ditulis ke logs/functest_audio/ (di-gitignore; rekaman = data pribadi).
  lifecycle: python -m app.functest lifecycle --model finetuned
             -> mode mic; Start/Stop 3x; bunuh paksa server ASR; cek status Error; keluar lewat --exit.
--exit quit  = POST /api/quit (tombol Quit) ; --exit break = CTRL_BREAK ke grup proses app (setara Ctrl+C di
konsol; Ctrl+C asli tidak bisa dikirim ke proses lain tanpa ikut mengenai proses penguji).
Setelah keluar: tasklist untuk PID app + server, dan port UI/ASR harus bebas.
"""
from __future__ import annotations

import argparse
import json
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

from .proc import ROOT, find_processes, port_open


def post(port: int, path: str) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method="POST", data=b"")
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        return json.loads(e.read())


def tasklist_has(pid: int) -> bool:
    r = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH", "/FO", "CSV"], capture_output=True, text=True,
                       check=False)
    return f'"{pid}"' in r.stdout


class Collector:
    def __init__(self, port: int):
        import websocket

        self.events: list[dict] = []
        self.ws = websocket.create_connection(f"ws://127.0.0.1:{port}/ws", timeout=10)
        self.ws.settimeout(0.5)
        self._stop = threading.Event()
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self):
        import websocket

        while not self._stop.is_set():
            try:
                raw = self.ws.recv()
            except websocket.WebSocketTimeoutException:
                continue
            except Exception:  # noqa: BLE001
                return
            if raw:
                self.events.append({"t_recv": time.perf_counter(), **json.loads(raw)})

    def wait_state(self, states, timeout: float, after: int = 0) -> dict | None:
        end = time.perf_counter() + timeout
        while time.perf_counter() < end:
            for e in self.events[after:]:
                st = e.get("state") if e.get("type") == "status" else (
                    (e.get("status") or {}).get("state") if e.get("type") == "snapshot" else None)
                if st in states:
                    return e
            time.sleep(0.05)
        return None

    def close(self):
        self._stop.set()
        try:
            self.ws.close()
        except Exception:  # noqa: BLE001, S110
            pass


def build_multiturn_wavs(ids: list[str], gaps: list[float]):
    """Tulis WAV tunggal (salinan) dan gabungan per jeda. Return (daftar wav urut sesi, rencana)."""
    import numpy as np
    import soundfile as sf

    sys.path.insert(0, str(ROOT / "eval_cs"))
    import common

    out_dir = ROOT / "logs" / "functest_audio" / time.strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    singles, waves = [], []
    for i in ids:
        p = common.RECORDINGS / "spk01" / f"{i}.wav"
        x, sr = common.read_wav_float(p)
        assert sr == 16000, sr
        waves.append((x.mean(axis=1) if x.ndim > 1 else x).astype(np.float32))
        singles.append(str(p))
    plan = {"ids": ids, "gaps": gaps, "singles": singles, "concats": []}
    for g in gaps:
        parts = []
        for k, w in enumerate(waves):
            parts.append(w)
            if k < len(waves) - 1:
                parts.append(np.zeros(round(g * 16000), np.float32))
        path = out_dir / f"concat_{'_'.join(ids)}_gap{g:g}.wav"
        sf.write(str(path), np.concatenate(parts), 16000, subtype="FLOAT")
        plan["concats"].append({"gap_s": g, "path": str(path)})
    return singles + [c["path"] for c in plan["concats"]], plan


def _words(text: str) -> list[str]:
    sys.path.insert(0, str(ROOT / "eval_cs"))
    import common

    return common.text_norm(text or "").split()


def _wer(hyp: list[str], ref: list[str]) -> float:
    d = list(range(len(ref) + 1))
    for i, h in enumerate(hyp, 1):
        prev, d[0] = d[0], i
        for j, r in enumerate(ref, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (h != r))
    return d[len(ref)] / max(1, len(ref))


def _trigrams(w: list[str]) -> set:
    return {tuple(w[i:i + 3]) for i in range(len(w) - 2)}


def analyse_multiturn(res: dict, events: list[dict], plan: dict) -> None:
    """Bandingkan giliran sesi gabungan dengan replay tunggal (sesi 1..n)."""
    import csv

    ids = plan["ids"]
    n = len(ids)
    with open(ROOT / "eval_cs" / "sentences.csv", encoding="utf-8") as f:
        truth = {r["id"]: r["intent"] for r in csv.DictReader(f)}
    finals = {(e["session"], e["turn"]): e for e in events if e.get("type") == "final"}
    reps = {(e["session"], e["turn"]): e["reply"] for e in events if e.get("type") == "reply"}
    parts: dict = {}
    for e in events:
        if e.get("type") == "partial":
            parts.setdefault((e["session"], e["turn"]), []).append(e["text"])
    single = []
    for k in range(n):  # sesi k+1 = rekaman ids[k] sendiri
        fs = sorted((t, e) for (s_, t), e in finals.items() if s_ == k + 1)
        single.append({"id": ids[k], "n_turns": len(fs), "text": " ".join(e["text"] for _t, e in fs).strip(),
                       "intent": (reps.get((k + 1, fs[0][0])) or {}).get("intent") if fs else None})
    res["multiturn_singles"] = single
    res["multiturn"] = []
    ok_all = True
    for gi, c in enumerate(plan["concats"]):
        sidx = n + 1 + gi
        fs = sorted((t, e) for (s_, t), e in finals.items() if s_ == sidx)
        turns = []
        for i, (t, e) in enumerate(fs):
            w = _words(e["text"])
            wers = [_wer(w, _words(x["text"])) for x in single]
            rp = reps.get((sidx, t)) or {}
            own = i if i < n else None
            other_tri = set().union(*[_trigrams(_words(fs[j][1]["text"])) for j in range(len(fs)) if j != i]) \
                if len(fs) > 1 else set()
            own_tri = _trigrams(w) | (_trigrams(_words(single[own]["text"])) if own is not None else set())
            contaminated = [p for p in parts.get((sidx, t), []) if (_trigrams(_words(p)) & other_tri) - own_tri]
            row = {"turn": t, "id": ids[own] if own is not None else None, "final": e["text"],
                   "single_final": single[own]["text"] if own is not None else None,
                   "wer_vs_own_single": round(wers[own], 3) if own is not None else None,
                   "best_match": ids[min(range(n), key=lambda j: wers[j])],
                   "len_ratio": round(len(w) / max(1, len(_words(single[own]["text"]))), 2) if own is not None else None,
                   "intent": rp.get("intent"), "intent_truth": truth.get(ids[own]) if own is not None else None,
                   "intent_single": single[own]["intent"] if own is not None else None,
                   "confidence": rp.get("confidence"), "fallback": rp.get("fallback"), "reply": rp.get("reply"),
                   "n_partials": len(parts.get((sidx, t), [])),
                   "contaminated_partials": contaminated[:3], "latency": e.get("latency"),
                   "total_response_s": rp.get("total_response_s")}
            row["ok"] = (own is not None and row["best_match"] == ids[own] and row["wer_vs_own_single"] <= 0.5
                         and row["len_ratio"] <= 1.5 and not contaminated and row["intent"] == row["intent_truth"])
            turns.append(row)
        g_ok = len(fs) == n and all(r["ok"] for r in turns)
        ok_all &= g_ok
        res["multiturn"].append({"gap_s": c["gap_s"], "session": sidx, "n_turns": len(fs), "ok": g_ok,
                                 "turns": turns})
    res["checks"]["singles_one_turn_each"] = all(x["n_turns"] == 1 for x in single)
    res["checks"]["multiturn_isolated"] = ok_all


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["replay", "lifecycle", "multiturn"])
    ap.add_argument("--ids", nargs="+", default=["cs01", "cs09", "cs29", "cs53"], help="multiturn: id spk01")
    ap.add_argument("--gaps", nargs="+", type=float, default=[2.0, 1.0, 5.0], help="multiturn: jeda hening (s)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--wavs", nargs="*", default=[])
    ap.add_argument("--exit", choices=["quit", "break"], default="quit")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--asr-port", type=int, default=9090)
    ap.add_argument("--mic-seconds", type=float, default=3.0)
    ap.add_argument("--out", required=True, help="JSON hasil uji")
    ap.add_argument("--app-args", nargs=argparse.REMAINDER, default=[],
                    help="argumen tambahan untuk app.run (letakkan paling akhir), mis. --confidence-threshold 0.7")
    args = ap.parse_args(argv)

    cmd = [sys.executable, "-m", "app.run", "--model", args.model, "--no-browser", "--port", str(args.port),
           "--asr-port", str(args.asr_port)]
    if args.mode == "multiturn":
        args.wavs, mt_plan = build_multiturn_wavs(args.ids, args.gaps)
    if args.mode in ("replay", "multiturn"):
        cmd += ["--input-wav", *args.wavs]
    cmd += args.app_args
    busy = [x for x in (args.port, args.asr_port) if port_open(x)]
    if busy:  # jangan pernah mengendalikan aplikasi lain (mis. sesi mic pengguna) yang memakai port yang sama
        print(f"ERROR: port {busy} sudah dipakai proses lain; pakai --port/--asr-port lain", file=sys.stderr)
        return 2
    # proses yang sudah ada sebelum uji (mis. aplikasi lain milik pengguna) tidak dihitung sebagai sisa
    pre_existing = {str(p.get("ProcessId")) for pat in ("asr_server.server", "app.run") for p in find_processes(pat)}
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
    t0 = time.perf_counter()
    app = subprocess.Popen(cmd, cwd=str(ROOT), creationflags=flags, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    out_lines: list[str] = []
    threading.Thread(target=lambda: [out_lines.append(x.rstrip()) for x in app.stdout], daemon=True).start()
    res = {"cmd": cmd, "mode": args.mode, "model": args.model, "app_pid": app.pid, "checks": {}}
    end = time.perf_counter() + 60
    while not port_open(args.port) and time.perf_counter() < end:
        time.sleep(0.2)
    col = Collector(args.port)
    try:
        ready = col.wait_state({"ready", "error"}, 240)
        res["ready_after_s"] = round(time.perf_counter() - t0, 2)
        res["checks"]["server_ready"] = bool(ready) and (ready.get("state") or ready["status"]["state"]) == "ready"
        snap = next(e for e in col.events if e["type"] == "snapshot")
        session_log = None
        for line in out_lines:
            if "log sesi:" in line:
                session_log = line.split("log sesi:", 1)[1].strip()
        res["session_log"] = session_log
        res["config"] = {k: snap.get("config", {}).get(k) for k in ("model", "preset", "endpoint_silence_s",
                                                                       "final_wait_s", "source")}
        if args.mode in ("replay", "multiturn"):
            res["sessions"] = []
            for w in args.wavs:
                n0 = len(col.events)
                r = post(args.port, "/api/start")
                st = col.wait_state({"stopped", "error"}, 60, after=n0)
                res["sessions"].append({"wav": w, "start": r, "end_state": st.get("state") if st else None})
            res["checks"]["all_stopped"] = all(s["end_state"] == "stopped" for s in res["sessions"])
            finals = [e for e in col.events if e.get("type") == "final"]
            starts = {(e["session"], e["turn"]) for e in col.events if e.get("type") == "intent_start"}
            reps = {(e["session"], e["turn"]): e for e in col.events if e.get("type") == "reply"}
            res["turn_flow"] = []
            for f in finals:
                k = (f["session"], f["turn"])
                parts = [e for e in col.events if e.get("type") == "partial" and (e["session"], e["turn"]) == k]
                rp = (reps.get(k) or {}).get("reply") or {}
                res["turn_flow"].append({
                    "session": k[0], "turn": k[1], "n_partials": len(parts),
                    "first_partial": parts[0]["text"] if parts else None,
                    "last_partial": parts[-1]["text"] if parts else None,
                    "final": f["text"], "final_status": f["status"], "latency": f.get("latency"),
                    "intent_start_seen": k in starts, "reply_seen": k in reps,
                    "order_ok": (k in reps and col.events.index(f) < col.events.index(reps[k])),
                    **{x: rp.get(x) for x in ("text_norm", "intent", "confidence", "top3", "fallback", "template_id",
                                              "number", "number_echoed", "inference_ms", "intent_wait_ms",
                                              "final_s", "total_response_s", "reply")}})
            res["checks"]["every_final_has_reply"] = bool(finals) and all(
                t["intent_start_seen"] and t["reply_seen"] and t["order_ok"] for t in res["turn_flow"])
            if args.mode == "multiturn":
                analyse_multiturn(res, col.events, mt_plan)
        else:
            cyc = []
            for _i in range(3):
                n0 = len(col.events)
                r1 = post(args.port, "/api/start")
                lis = col.wait_state({"listening", "error"}, 15, after=n0)
                time.sleep(args.mic_seconds)
                r2 = post(args.port, "/api/stop")
                st = col.wait_state({"stopped", "error"}, 15, after=n0)
                lv = sum(1 for e in col.events[n0:] if e.get("type") == "level")
                cyc.append({"start": r1, "listening": bool(lis and lis.get("state") == "listening"), "stop": r2,
                            "end_state": st.get("state") if st else None, "level_events": lv})
            res["cycles"] = cyc
            res["checks"]["start_stop_3x"] = all(c["listening"] and c["end_state"] == "stopped" for c in cyc)
            # bunuh paksa server ASR saat Ready, lalu harus muncul status Error
            spid = None
            for line in Path(session_log).read_text(encoding="utf-8").splitlines():
                e = json.loads(line)
                if e.get("type") == "server_spawn":
                    spid = e["pid"]
            res["server_pid"] = spid
            n0 = len(col.events)
            # Start sesi mic lalu bunuh server saat Listening
            post(args.port, "/api/start")
            col.wait_state({"listening"}, 15, after=n0)
            time.sleep(1.0)
            t_kill = time.perf_counter()
            k = subprocess.run(["taskkill", "/PID", str(spid), "/T", "/F"], capture_output=True, text=True,
                               check=False)
            res["kill_output"] = k.stdout.strip()
            err = col.wait_state({"error"}, 15, after=n0)
            res["error_after_kill_s"] = round(time.perf_counter() - t_kill, 2) if err else None
            res["error_message"] = err.get("message") if err else None
            res["checks"]["error_shown_after_kill"] = bool(err)
            r3 = post(args.port, "/api/start")
            res["start_after_error"] = r3
            res["checks"]["start_refused_in_error"] = not r3.get("ok")
        # keluar
        t_exit = time.perf_counter()
        if args.exit == "quit":
            res["quit_response"] = post(args.port, "/api/quit")
        else:
            app.send_signal(signal.CTRL_BREAK_EVENT)
        try:
            app.wait(timeout=40)
        except subprocess.TimeoutExpired:
            res["checks"]["app_exited"] = False
            app.kill()
        res["exit_s"] = round(time.perf_counter() - t_exit, 2)
        res["app_returncode"] = app.returncode
    finally:
        col.close()
    time.sleep(1.0)
    spid = res.get("server_pid")
    if spid is None and res.get("session_log"):
        for line in Path(res["session_log"]).read_text(encoding="utf-8").splitlines():
            e = json.loads(line)
            if e.get("type") == "server_spawn":
                spid = e["pid"]
    res["server_pid"] = spid
    res["checks"].setdefault("app_exited", app.returncode is not None)
    res["after_exit"] = {"tasklist_app_pid": tasklist_has(app.pid),
                         "tasklist_server_pid": tasklist_has(spid) if spid else None,
                         "ui_port_open": port_open(args.port), "asr_port_open": port_open(args.asr_port),
                         "asr_server_processes": [p for p in find_processes("asr_server.server")
                                                  if str(p.get("ProcessId")) not in pre_existing],
                         "app_run_processes": [p for p in find_processes("app.run")
                                               if str(p.get("ProcessId")) not in pre_existing],
                         "pre_existing_ignored": sorted(pre_existing)}
    res["checks"]["no_leftover"] = (not res["after_exit"]["tasklist_app_pid"]
                                    and not res["after_exit"]["asr_server_processes"]
                                    and not res["after_exit"]["app_run_processes"]
                                    and not res["after_exit"]["tasklist_server_pid"]
                                    and not res["after_exit"]["ui_port_open"] and not res["after_exit"]["asr_port_open"])
    if res.get("session_log"):
        evs = [json.loads(x) for x in Path(res["session_log"]).read_text(encoding="utf-8").splitlines() if x]
        sd = next((e for e in evs if e.get("type") == "shutdown"), None)
        res["shutdown_event"] = sd
        res["checks"]["clean_shutdown_logged"] = bool(sd) and sd.get("port_free") is True
    res["app_stdout_tail"] = out_lines[-12:]
    res["n_events"] = len(col.events)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(res["checks"], indent=1))
    return 0 if all(res["checks"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
