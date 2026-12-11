"""Uji fungsi jalur browser (--source browser) tanpa browser sungguhan (BUKAN eksperimen).

Klien uji berperan sebagai tab browser: WebSocket /ws yang sama, perintah {"type":"start"/"stop"/"ping"/"rtt"},
audio = frame biner int16le 1600 sampel (100 ms) dikirim waktu nyata, persis format app/static/app.js. Konversi
float -> int16 sama dengan app.js. AudioWorklet/getUserMedia (resampling di browser) TIDAK tercakup di sini.

  replay : python -m app.browsertest replay --model finetuned --wavs a.wav b.wav c.wav --out hasil.json
           -> (1) app.run --input-wav (acuan) lalu (2) app.run --source browser dengan WAV yang sama dikirim sebagai
              frame browser; bandingkan teks final dan intent per rekaman.
  hosting: python -m app.browsertest hosting --model finetuned --wav a.wav --out hasil.json
           -> app.run --hosting --source browser --lock-idle-s 6 dengan ADMIN_TOKEN acak (hanya di env proses uji):
              kunci satu pengguna (dua tab), privasi antartab, lepas saat tab ditutup, lepas setelah idle tanpa
              audio, Quit/api-start ditolak, /admin/logs (token benar 200 zip, salah/tanpa 403),
              --hosting --save-audio ditolak.
Port default 8766/9092 (bukan 8765/9090); menolak jalan bila port terpakai.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import secrets
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from .functest import find_processes, post, tasklist_has
from .proc import ROOT, port_open

CHUNK = 1600


class Tab:
    """Satu 'tab browser': WebSocket /ws, kumpulkan event, kirim perintah dan audio."""

    def __init__(self, port: int, name: str):
        import websocket

        self.name = name
        self.events: list[dict] = []
        self.ws = websocket.create_connection(f"ws://127.0.0.1:{port}/ws", timeout=10)
        self.ws.settimeout(0.5)
        self._stop = threading.Event()
        self._send_lock = threading.Lock()
        self.client_id = None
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
            if not raw:
                continue
            e = {"t_recv": time.perf_counter(), **json.loads(raw)}
            if e.get("type") == "hello":
                self.client_id = e.get("client_id")
            self.events.append(e)

    def send(self, obj: dict):
        with self._send_lock:
            self.ws.send(json.dumps(obj))

    def send_audio(self, pcm: bytes):
        with self._send_lock:
            self.ws.send_binary(pcm)

    def wait(self, pred, timeout: float, after: int = 0):
        end = time.perf_counter() + timeout
        while time.perf_counter() < end:
            for e in self.events[after:]:
                if pred(e):
                    return e
            time.sleep(0.05)
        return None

    def status(self) -> str | None:
        for e in reversed(self.events):
            if e.get("type") == "status":
                return e.get("state")
            if e.get("type") == "snapshot" and e.get("status"):
                return e["status"].get("state")
        return None

    def close(self):
        self._stop.set()
        try:
            self.ws.close()
        except Exception:  # noqa: BLE001, S110
            pass


def to_int16(x: np.ndarray) -> bytes:
    """Sama dengan app.js: round(x * 32768) dijepit ke [-32768, 32767] = kebalikan persis /32768 di backend, jadi
    audio yang asalnya 16-bit (WAV PCM_16 spk01) sampai di backend bit-identik."""
    return np.clip(np.round(x.astype(np.float64) * 32768.0), -32768, 32767).astype("<i2").tobytes()


def browser_replay(tab: Tab, wave: np.ndarray, tail_s: float, ping: bool = True) -> dict:
    """Start -> kirim WAV waktu nyata + hening ekor -> Stop; kembalikan ringkasan sesi dari sisi tab."""
    n0 = len(tab.events)
    tab.send({"type": "start", "audio_info": {"test_client": "app.browsertest", "format": "int16le",
                                              "chunk_samples": CHUNK, "context_rate": 16000}})
    r = tab.wait(lambda e: e.get("type") == "start_result", 15, n0)
    if not r or not r.get("ok"):
        return {"start": r, "ok": False}
    tab.wait(lambda e: e.get("type") == "status" and e.get("state") == "listening", 15, n0)
    n_wav = -(-len(wave) // CHUNK)
    n_tail = round(tail_s * 10)
    t0 = time.perf_counter()
    pings: dict[int, float] = {}
    pid = 0
    for k in range(n_wav + n_tail):
        target = t0 + k * 0.1
        while (d := target - time.perf_counter()) > 0:
            time.sleep(min(d, 0.005) if d < 0.02 else d - 0.01)
        chunk = wave[k * CHUNK:(k + 1) * CHUNK] if k < n_wav else np.zeros(CHUNK, np.float32)
        if len(chunk) < CHUNK:
            chunk = np.concatenate([chunk, np.zeros(CHUNK - len(chunk), np.float32)])
        tab.send_audio(to_int16(chunk))
        if ping and k % 20 == 0:  # ping tiap 2 s, seperti app.js
            pid += 1
            pings[pid] = time.perf_counter()
            tab.send({"type": "ping", "id": pid})
        for e in tab.events[n0:]:
            if e.get("type") == "pong" and e.get("id") in pings:
                tab.send({"type": "rtt", "rtt_ms": (e["t_recv"] - pings.pop(e["id"])) * 1000})
        if k >= n_wav + 9:  # sesudah WAV habis: berhenti bila semua giliran sudah final + dibalas
            sess = [e for e in tab.events[n0:] if e.get("type") in ("turn", "final", "reply")]
            nt = len({e["turn"] for e in sess if e["type"] == "turn"})
            nf = len({e["turn"] for e in sess if e["type"] == "final"})
            nr = len({e["turn"] for e in sess if e["type"] == "reply"})
            if nt and nt == nf == nr:
                break
    tab.send({"type": "stop"})
    st = tab.wait(lambda e: e.get("type") == "status" and e.get("state") in ("stopped", "error"), 30, n0)
    ev = tab.events[n0:]
    sidx = next((e["session"] for e in ev if e.get("type") == "session_start"), None)
    finals = sorted((e for e in ev if e.get("type") == "final"), key=lambda e: e["turn"])
    reps = {e["turn"]: e["reply"] for e in ev if e.get("type") == "reply"}
    return {"ok": bool(st) and st.get("state") == "stopped", "session": sidx, "end_state": st and st.get("state"),
            "finals": [{"turn": f["turn"], "text": f["text"], "status": f["status"], "latency": f.get("latency"),
                        "intent": reps.get(f["turn"], {}).get("intent"),
                        "confidence": reps.get(f["turn"], {}).get("confidence"),
                        "fallback": reps.get(f["turn"], {}).get("fallback"),
                        "total_response_s": reps.get(f["turn"], {}).get("total_response_s"),
                        "net_rtt_ms": reps.get(f["turn"], {}).get("net_rtt_ms")} for f in finals],
            "n_pongs": sum(1 for e in ev if e.get("type") == "pong")}


def launch(args, extra: list[str], env_extra: dict | None = None):
    cmd = [sys.executable, "-m", "app.run", "--model", args.model, "--no-browser", "--port", str(args.port),
           "--asr-port", str(args.asr_port), *extra]
    env = {**os.environ, **(env_extra or {})}
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
    app = subprocess.Popen(cmd, cwd=str(ROOT), creationflags=flags, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, encoding="utf-8", errors="replace", env=env)
    lines: list[str] = []
    threading.Thread(target=lambda: [lines.append(x.rstrip()) for x in app.stdout], daemon=True).start()
    end = time.perf_counter() + 60
    while not port_open(args.port) and time.perf_counter() < end and app.poll() is None:
        time.sleep(0.2)
    return app, lines, cmd


def wait_ready(port: int, timeout: float = 240) -> bool:
    end = time.perf_counter() + timeout
    while time.perf_counter() < end:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=5) as r:
                st = json.loads(r.read()).get("state")
            if st in ("ready", "error"):
                return st == "ready"
        except OSError:
            pass
        time.sleep(0.5)
    return False


def shutdown(app, port: int, hosting: bool) -> dict:
    """Mode hosting menolak /api/quit: keluar dengan CTRL_BREAK (setara Ctrl+C operator)."""
    if not hosting:
        post(port, "/api/quit")
    elif sys.platform == "win32":
        app.send_signal(signal.CTRL_BREAK_EVENT)
    else:
        app.send_signal(signal.SIGINT)
    try:
        app.wait(timeout=40)
    except subprocess.TimeoutExpired:
        app.kill()
    return {"returncode": app.returncode, "app_alive": tasklist_has(app.pid) if sys.platform == "win32" else None}


def http(method: str, port: int, path: str, headers: dict | None = None) -> tuple[int, bytes, dict]:
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method=method, headers=headers or {},
                                 data=b"" if method == "POST" else None)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.read(), dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, e.read(), dict(e.headers)


def read_wave(p: str) -> np.ndarray:
    from .audio import read_wav_16k

    return read_wav_16k(Path(p))


# ------------------------------------------------------------------ mode replay
def run_replay(args) -> dict:
    res = {"mode": "replay", "model": args.model, "wavs": args.wavs, "checks": {}}
    if args.browser_only:  # hanya jalur browser (mis. ukur latency per kombinasi thread)
        return run_browser_only(args, res)
    # (1) acuan: --input-wav lewat functest replay (alat yang sudah ada)
    ref_out = Path(args.out).with_suffix(".inputwav.json")
    r = subprocess.run([sys.executable, "-m", "app.functest", "replay", "--model", args.model, "--wavs", *args.wavs,
                        "--port", str(args.port), "--asr-port", str(args.asr_port), "--exit", "quit",
                        "--out", str(ref_out)], cwd=str(ROOT), capture_output=True, text=True, check=False)
    ref = json.loads(ref_out.read_text(encoding="utf-8"))
    res["inputwav_checks"] = ref["checks"]
    by_sess: dict[int, list] = {}
    for t in ref["turn_flow"]:
        by_sess.setdefault(t["session"], []).append(t)
    ref_rows = [sorted(by_sess.get(i + 1, []), key=lambda x: x["turn"]) for i in range(len(args.wavs))]
    res["inputwav_rc"] = r.returncode
    # (2) jalur browser
    rows = browser_rows(args, res)
    comp = []
    for w, ref_t, b in zip(args.wavs, ref_rows, rows, strict=True):
        bt = b.get("finals", [])
        comp.append({"wav": Path(w).name,
                     "inputwav": [{"text": t["final"], "intent": t["intent"], "confidence": t["confidence"],
                                   "fallback": t["fallback"], "final_s": (t.get("latency") or {}).get("final_s"),
                                   "total_response_s": t["total_response_s"]} for t in ref_t],
                     "browser": bt, "browser_ok": b.get("ok"), "n_pongs": b.get("n_pongs"),
                     "same_text": [t["final"] for t in ref_t] == [t["text"] for t in bt],
                     "same_intent": [t["intent"] for t in ref_t] == [t["intent"] for t in bt]})
    res["comparison"] = comp
    res["checks"]["browser_sessions_ok"] = all(c["browser_ok"] for c in comp)
    res["checks"]["same_intent_all"] = all(c["same_intent"] for c in comp)
    res["checks"]["rtt_measured"] = all((c["n_pongs"] or 0) > 0 for c in comp)
    res["same_text_count"] = sum(c["same_text"] for c in comp)
    return res


def thread_args(args) -> list[str]:
    out = []
    if args.cpu_threads is not None:
        out += ["--cpu-threads", str(args.cpu_threads)]
    if args.intent_threads is not None:
        out += ["--intent-threads", str(args.intent_threads)]
    return out


def mem_snapshot(port: int, asr_port: int) -> dict | None:
    """Windows: working set dan puncaknya (MB) proses app.run dan asr_server milik uji ini (indikasi kebutuhan RAM;
    di Linux angkanya bisa berbeda). Dibaca sekali, sebelum shutdown."""
    if sys.platform != "win32":
        return None
    ps = ("$r=@{}; Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | ForEach-Object { "
          f"$k = if ($_.CommandLine -like '*app.run*--port {port}*') {{'app'}} "
          f"elseif ($_.CommandLine -like '*asr_server.server*--port {asr_port}*') {{'asr_server'}} else {{$null}}; "
          "if ($k) { $p = Get-Process -Id $_.ProcessId -ErrorAction SilentlyContinue; if ($p) { "
          "if (-not $r[$k]) { $r[$k] = @{ws_mb=0; peak_ws_mb=0; private_mb=0} }; "
          "$r[$k].ws_mb += [math]::Round($p.WorkingSet64/1MB); $r[$k].peak_ws_mb += [math]::Round($p.PeakWorkingSet64/1MB); "
          "$r[$k].private_mb += [math]::Round($p.PrivateMemorySize64/1MB) } } }; $r | ConvertTo-Json -Compress")
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=60,
                       check=False)
    try:
        return json.loads(r.stdout.strip() or "null")
    except json.JSONDecodeError:
        return {"error": r.stdout[-300:] + r.stderr[-300:]}


def browser_rows(args, res: dict) -> list[dict]:
    """Jalankan app.run --source browser lalu putar tiap WAV sebagai frame browser di satu tab."""
    app, lines, cmd = launch(args, ["--source", "browser", *thread_args(args)])
    res["cmd"] = cmd
    t0 = time.perf_counter()
    try:
        res["checks"]["server_ready"] = wait_ready(args.port)
        res["ready_after_s"] = round(time.perf_counter() - t0, 2)
        tab = Tab(args.port, "A")
        rows = [browser_replay(tab, read_wave(w), tail_s=4.3) for w in args.wavs]
        tab.close()
        time.sleep(1.0)
        res["memory_mb"] = mem_snapshot(args.port, args.asr_port)
    finally:
        res["shutdown"] = shutdown(app, args.port, hosting=False)
    res["app_stdout_tail"] = lines[-8:]
    res["session_log"] = next((x.split("log sesi:", 1)[1].strip() for x in lines if "log sesi:" in x), None)
    return rows


def run_browser_only(args, res: dict) -> dict:
    rows = browser_rows(args, res)
    res["browser"] = [{"wav": Path(w).name, **b} for w, b in zip(args.wavs, rows, strict=True)]
    res["checks"]["browser_sessions_ok"] = all(b.get("ok") for b in rows)
    res["checks"]["every_final_has_reply"] = all(f.get("total_response_s") is not None
                                                 for b in rows for f in b.get("finals", []))
    return res


# ------------------------------------------------------------------ mode hosting
def run_hosting(args) -> dict:
    res = {"mode": "hosting", "model": args.model, "checks": {}}
    # --hosting --save-audio harus ditolak sebelum apa pun dijalankan
    r = subprocess.run([sys.executable, "-m", "app.run", "--model", args.model, "--hosting", "--source", "browser",
                        "--save-audio", "--no-browser", "--port", str(args.port), "--asr-port", str(args.asr_port)],
                       cwd=str(ROOT), capture_output=True, text=True, timeout=120, check=False)
    res["save_audio_refused"] = {"rc": r.returncode, "stderr_tail": r.stderr.strip().splitlines()[-1:]}
    res["checks"]["save_audio_refused"] = r.returncode == 2 and not port_open(args.port)
    token = secrets.token_urlsafe(24)  # hanya di env proses uji; tidak ditulis ke file
    app, lines, cmd = launch(args, ["--hosting", "--source", "browser", "--lock-idle-s", str(args.lock_idle_s)],
                             env_extra={"ADMIN_TOKEN": token})
    res["cmd"] = cmd
    wave = read_wave(args.wav)
    try:
        res["checks"]["server_ready"] = wait_ready(args.port)
        a, b = Tab(args.port, "A"), Tab(args.port, "B")
        time.sleep(0.5)
        snap = next(e for e in a.events if e.get("type") == "snapshot")
        res["config_seen"] = {k: snap["config"].get(k) for k in ("source", "hosting", "lock_idle_s", "save_audio")}
        # A memegang sesi; B mencoba Start selama A merekam
        nA = len(a.events)
        a.send({"type": "start", "audio_info": {"test_client": "A"}})
        ra = a.wait(lambda e: e.get("type") == "start_result", 15, nA)
        a.wait(lambda e: e.get("type") == "status" and e.get("state") == "listening", 15, nA)
        for k in range(10):
            a.send_audio(to_int16(wave[k * CHUNK:(k + 1) * CHUNK]))
            time.sleep(0.1)
        nB = len(b.events)
        b.send({"type": "start"})
        rb = b.wait(lambda e: e.get("type") == "start_result", 15, nB)
        res["lock"] = {"a_start": ra, "b_start": rb, "b_status": b.status()}
        res["checks"]["second_tab_refused_in_use"] = bool(ra and ra.get("ok")) and bool(rb) and rb.get("in_use") is True \
            and rb.get("error") == "The assistant is in use, please try again in a few minutes"
        res["checks"]["second_tab_sees_busy"] = b.status() == "busy"
        # A menyelesaikan ucapan; B tidak boleh menerima isi sesi A
        for k in range(10, -(-len(wave) // CHUNK) + 45):
            chunk = wave[k * CHUNK:(k + 1) * CHUNK]
            if len(chunk) < CHUNK:
                chunk = np.concatenate([chunk, np.zeros(CHUNK - len(chunk), np.float32)])
            a.send_audio(to_int16(chunk))
            time.sleep(0.1)
        a.wait(lambda e: e.get("type") == "reply", 20, nA)
        a.send({"type": "stop"})
        a.wait(lambda e: e.get("type") == "status" and e.get("state") == "stopped", 30, nA)
        leaked = [e["type"] for e in b.events if e.get("type") in ("partial", "final", "reply", "turn", "level",
                                                                   "session_start", "session_stop")]
        res["a_session_texts"] = [e["text"] for e in a.events[nA:] if e.get("type") == "final"]
        res["checks"]["owner_got_reply"] = any(e.get("type") == "reply" for e in a.events[nA:])
        res["checks"]["no_session_leak_to_other_tab"] = not leaked
        res["checks"]["still_busy_after_stop_while_owner_open"] = b.status() == "busy"
        # A menutup tab -> kunci lepas -> B melihat status bukan busy dan bisa Start
        nB = len(b.events)
        a.close()
        rel = b.wait(lambda e: e.get("type") == "status" and e.get("state") != "busy", 20, nB)
        res["checks"]["lock_released_on_tab_close"] = bool(rel)
        nB = len(b.events)
        b.send({"type": "start", "audio_info": {"test_client": "B"}})
        rb2 = b.wait(lambda e: e.get("type") == "start_result", 15, nB)
        res["checks"]["other_tab_can_start_after_close"] = bool(rb2 and rb2.get("ok"))
        # B tidak mengirim audio sama sekali -> sesi dihentikan & kunci lepas setelah lock_idle_s
        c = Tab(args.port, "C")
        time.sleep(0.5)
        res["c_status_while_b_holds"] = c.status()
        t_idle0 = time.perf_counter()
        st = b.wait(lambda e: e.get("type") == "status" and e.get("state") == "stopped", args.lock_idle_s + 20, nB)
        nC = len(c.events)
        relc = c.wait(lambda e: e.get("type") == "status" and e.get("state") != "busy", 10, 0) if st else None
        res["idle_release_after_s"] = round(time.perf_counter() - t_idle0, 1) if st else None
        c.send({"type": "start", "audio_info": {"test_client": "C"}})
        rc_ = c.wait(lambda e: e.get("type") == "start_result", 15, nC)
        res["checks"]["idle_session_stopped_and_lock_released"] = bool(st) and bool(relc) and bool(rc_ and rc_.get("ok"))
        c.send({"type": "stop"})
        c.wait(lambda e: e.get("type") == "status" and e.get("state") == "stopped", 30, nC)
        # HTTP: quit/start ditolak, admin logs
        res["http"] = {}
        code, _b, _h = http("POST", args.port, "/api/quit")
        res["http"]["quit"] = code
        code, _b, _h = http("POST", args.port, "/api/start")
        res["http"]["api_start"] = code
        code, _b, _h = http("GET", args.port, "/admin/logs")
        res["http"]["admin_no_token"] = code
        code, _b, _h = http("GET", args.port, "/admin/logs", {"Authorization": "Bearer wrong-" + token[:4]})
        res["http"]["admin_wrong_token"] = code
        code, _b, _h = http("GET", args.port, "/admin/logs", {"X-Admin-Token": token + "x"})
        res["http"]["admin_wrong_token_hdr2"] = code
        code, body, hdr = http("GET", args.port, "/admin/logs", {"Authorization": f"Bearer {token}"})
        res["http"]["admin_right_token"] = code
        names = zipfile.ZipFile(io.BytesIO(body)).namelist() if code == 200 else []
        res["http"]["zip_files"] = len(names)
        res["http"]["zip_has_session_log"] = any(n.startswith("sessions/") for n in names)
        res["http"]["content_type"] = hdr.get("content-type") or hdr.get("Content-Type")
        res["checks"]["quit_refused_403"] = res["http"]["quit"] == 403
        res["checks"]["api_start_refused"] = res["http"]["api_start"] == 409
        res["checks"]["admin_403_without_or_wrong_token"] = (res["http"]["admin_no_token"] == 403
                                                            and res["http"]["admin_wrong_token"] == 403
                                                            and res["http"]["admin_wrong_token_hdr2"] == 403)
        res["checks"]["admin_200_zip_with_right_token"] = code == 200 and res["http"]["zip_has_session_log"]
        b.close()
        c.close()
        time.sleep(1.0)
    finally:
        res["shutdown"] = shutdown(app, args.port, hosting=True)
    res["app_stdout_tail"] = lines[-8:]
    res["session_log"] = next((x.split("log sesi:", 1)[1].strip() for x in lines if "log sesi:" in x), None)
    res["token_in_log"] = False
    if res["session_log"]:
        txt = Path(res["session_log"]).read_text(encoding="utf-8")
        res["token_in_log"] = token in txt
        evs = [json.loads(x) for x in txt.splitlines() if x.strip()]
        res["lock_events"] = [{k: e.get(k) for k in ("type", "reason")} for e in evs
                              if e["type"] in ("lock_acquired", "lock_released", "browser_idle_stop",
                                               "admin_logs_denied", "admin_logs_download")]
        res["n_net_rtt_events"] = sum(1 for e in evs if e["type"] == "net_rtt")
    res["checks"]["token_not_logged"] = not res["token_in_log"]
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["replay", "hosting"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--wavs", nargs="*", default=[])
    ap.add_argument("--wav", default=None)
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--asr-port", type=int, default=9092)
    ap.add_argument("--lock-idle-s", type=float, default=6.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--browser-only", action="store_true", help="replay: lewati acuan --input-wav")
    ap.add_argument("--cpu-threads", type=int, default=None, help="diteruskan ke app.run (replay jalur browser)")
    ap.add_argument("--intent-threads", type=int, default=None, help="diteruskan ke app.run (replay jalur browser)")
    args = ap.parse_args(argv)
    busy = [x for x in (args.port, args.asr_port) if port_open(x)]
    if busy:
        print(f"ERROR: port {busy} sudah dipakai proses lain; pakai --port/--asr-port lain", file=sys.stderr)
        return 2
    pre = {str(p.get("ProcessId")) for pat in ("asr_server.server", "app.run") for p in find_processes(pat)}
    res = run_replay(args) if args.mode == "replay" else run_hosting(args)
    time.sleep(1.0)
    left = [p for pat in ("asr_server.server", "app.run") for p in find_processes(pat)
            if str(p.get("ProcessId")) not in pre]
    res["checks"]["no_leftover"] = not left and not port_open(args.port) and not port_open(args.asr_port)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(res["checks"], indent=1))
    return 0 if all(res["checks"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
