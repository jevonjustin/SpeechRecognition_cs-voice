"""Backend FastAPI: UI statis, WebSocket event (/ws), perintah Start/Stop/Quit (/api/*).

Dijalankan lewat `python -m app.run` (eval_cs/.venv-eval), yang menyalakan server ASR sebagai proses anak lalu
membuat app ini dengan create_app(engine, on_quit). Lihat README.md.
"""
from __future__ import annotations

import asyncio
import contextlib
import hmac
import io
import json
import os
import time
import uuid
import zipfile
from pathlib import Path

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from .engine import BUSY_MESSAGE, SESSION_EVENT_TYPES

STATIC = Path(__file__).resolve().parent / "static"


def create_app(engine, on_quit, *, hosting: bool = False, log_dir: Path | None = None) -> FastAPI:
    app = FastAPI(title="CS Voice — Tahap B", docs_url=None, redoc_url=None, openapi_url=None)
    app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")

    @app.middleware("http")
    async def no_cache_static(request, call_next):  # cegah browser memakai app.js/app.css versi lama
        resp = await call_next(request)
        if request.url.path.startswith("/static/"):
            resp.headers["Cache-Control"] = "no-store"
        return resp

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/api/status")
    def status():
        return {"state": engine.state, "message": engine.message, "session": engine.session_index,
                "model": engine.model, "preset": engine.preset, "source": engine.source, "hosting": hosting}

    @app.post("/api/start")
    def start():
        r = engine.start()  # mode browser: ditolak (Start harus lewat WebSocket tab, untuk kunci satu pengguna)
        return JSONResponse(r, status_code=200 if r.get("ok") else 409)

    @app.post("/api/stop")
    def stop():
        r = engine.stop()
        return JSONResponse(r, status_code=200 if r.get("ok") else 409)

    @app.post("/api/quit")
    def quit_():
        if hosting:  # pengguna Space tidak boleh mematikan server
            return JSONResponse({"ok": False, "error": "Quit is disabled in hosting mode"}, status_code=403)
        engine.bus.publish({"type": "quit", "message": "The app was shut down with the Quit button"})
        on_quit()
        return {"ok": True}

    @app.get("/admin/logs")
    def admin_logs(request: Request):
        """Zip log sesi + log server. Token dari env ADMIN_TOKEN (tidak pernah di kode); header
        'Authorization: Bearer <token>' atau 'X-Admin-Token: <token>'. Token salah/kosong/env tidak diset -> 403."""
        want = os.environ.get("ADMIN_TOKEN", "")
        auth = request.headers.get("authorization", "")
        got = auth[7:].strip() if auth.lower().startswith("bearer ") else request.headers.get("x-admin-token", "")
        if not want or not got or not hmac.compare_digest(got.encode(), want.encode()):
            engine.bus.log({"type": "admin_logs_denied", "client": request.client.host if request.client else None})
            return JSONResponse({"ok": False, "error": "forbidden"}, status_code=403)
        base = Path(log_dir) if log_dir else engine.bus.log_path.parent.parent
        buf = io.BytesIO()
        n = 0
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for sub in ("sessions", "server"):
                for f in sorted((base / sub).glob("*")):
                    if f.is_file():
                        z.write(f, f"{sub}/{f.name}")
                        n += 1
        engine.bus.log({"type": "admin_logs_download", "n_files": n})
        name = f"cs_voice_logs_{time.strftime('%Y%m%d_%H%M%S')}.zip"
        return Response(buf.getvalue(), media_type="application/zip",
                        headers={"Content-Disposition": f'attachment; filename="{name}"'})

    def make_filter(cid: str):
        """Sumber browser: isi sesi hanya untuk tab pemiliknya; tab lain melihat status 'busy' selama kunci dipegang."""
        def filt(evt: dict):
            t = evt.get("type")
            if engine.source != "browser":
                return evt
            if t in SESSION_EVENT_TYPES:
                return evt if engine.session_owner(evt.get("session")) == cid else None
            if t == "status":
                holder = engine.lock_holder()
                if holder is not None and holder != cid and evt.get("state") != "error":
                    return {**evt, "state": "busy", "message": BUSY_MESSAGE}
            return evt
        return filt

    @app.websocket("/ws")
    async def ws(websocket: WebSocket):
        await websocket.accept()
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        cid = uuid.uuid4().hex[:12]
        filt = make_filter(cid)
        snap = engine.bus.subscribe(loop, q, filt)
        if engine.source == "browser":  # snapshot: hanya giliran/mute milik tab ini (tab baru = tidak ada)
            snap["turns"] = {}
            snap["mute"] = None
            if snap.get("status"):
                snap["status"] = filt(snap["status"])

        async def control(msg: dict):
            t = msg.get("type")
            if t == "ping":  # round-trip jaringan: dijawab langsung, tanpa lewat bus
                q.put_nowait({"type": "pong", "id": msg.get("id")})
            elif t == "rtt":
                engine.record_rtt(cid, float(msg.get("rtt_ms", 0)))
            elif t == "start":
                r = await asyncio.to_thread(engine.start, cid, msg.get("audio_info"))
                q.put_nowait({"type": "start_result", **r})
            elif t == "stop":
                r = await asyncio.to_thread(engine.stop, cid)
                q.put_nowait({"type": "stop_result", **r})
            elif t == "mute":
                r = await asyncio.to_thread(engine.set_mute, cid, bool(msg.get("on")))
                q.put_nowait({"type": "mute_result", **r})
            elif t == "typed":
                r = await asyncio.to_thread(engine.typed_input, cid, str(msg.get("value", "")))
                q.put_nowait({"type": "typed_result", **r})

        async def receiver():  # audio biner + perintah teks dari tab ini; deteksi tab ditutup
            try:
                while True:
                    msg = await websocket.receive()
                    if msg.get("type") == "websocket.disconnect":
                        break
                    if msg.get("bytes") is not None:
                        engine.browser_audio(cid, msg["bytes"])
                    elif msg.get("text"):
                        try:
                            await control(json.loads(msg["text"]))
                        except (ValueError, TypeError):
                            pass
            except Exception:  # noqa: BLE001, S110
                pass
            q.put_nowait({"type": "_close"})

        watcher = asyncio.create_task(receiver())
        try:
            await websocket.send_json({"type": "hello", "client_id": cid})
            await websocket.send_json({"type": "snapshot", **snap})
            while True:
                evt = await q.get()
                if evt.get("type") == "_close":
                    break
                await websocket.send_json(evt)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            engine.bus.unsubscribe(q)
            watcher.cancel()
            with contextlib.suppress(Exception):
                await websocket.close()
            if engine.source == "browser":
                await asyncio.to_thread(engine.client_gone, cid)

    return app


# ---------------------------------------------------------------------- siklus hidup penuh
def _versions(root: Path) -> dict:
    import platform
    import subprocess
    import sys
    from importlib import metadata

    from . import APP_VERSION
    from .proc import live_versions

    def ver(p):
        try:
            return metadata.version(p)
        except metadata.PackageNotFoundError:
            return None

    def git(*a):
        try:
            return subprocess.run(["git", *a], cwd=str(root), capture_output=True, text=True, timeout=10,
                                  check=False).stdout.strip()
        except OSError:
            return ""

    return {"app": APP_VERSION, "git_commit": git("rev-parse", "HEAD"), "git_branch": git("branch", "--show-current"),
            "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
            "backend_python": sys.version.split()[0], "backend_venv": sys.prefix, "platform": platform.platform(),
            "backend_packages": {p: ver(p) for p in ("fastapi", "uvicorn", "starlette", "websockets",
                                                    "websocket-client", "sounddevice", "numpy", "faster-whisper",
                                                    "onnxruntime", "soundfile", "torch", "transformers",
                                                    "tokenizers")},
            "live_venv": live_versions(), "build_info": _build_info(root)}


def _build_info(root: Path) -> dict | None:
    """BUILD_INFO.json (commit, sha256 model) ditulis skrip build image Docker (tidak dipublikasikan); laptop: None."""
    import json

    f = root / "BUILD_INFO.json"
    try:
        return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else None
    except (OSError, ValueError):
        return None


def serve(args) -> int:
    """Nyalakan server ASR (proses anak) -> backend (uvicorn) -> browser; matikan semuanya saat keluar."""
    import signal
    import threading
    import time
    import webbrowser
    from datetime import datetime

    import uvicorn

    from .engine import Engine, EventBus
    from .proc import ROOT, AsrServerProcess, find_processes, port_open

    t_app0 = time.perf_counter()
    tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    logs = Path(args.log_dir) if args.log_dir else ROOT / "logs"
    session_log = logs / "sessions" / f"{tag}.jsonl"
    intent = make_intent_service(args)  # validasi replies.json SEBELUM server ASR dinyalakan
    if intent is None:
        return 2
    ok, dialogue_book = make_dialogue_book(args, intent.book)
    if not ok:
        return 2
    if port_open(args.port):
        print(f"ERROR: port aplikasi {args.port} sudah dipakai", flush=True)
        return 2
    server = AsrServerProcess(args.model, args.preset, args.asr_port, logs / "server" / f"{tag}_asr_server.log",
                              cpu_threads=args.cpu_threads)
    bus = EventBus(session_log, t_app0)
    wavs = [Path(p) for p in (args.input_wav or [])]
    for p in wavs:
        if not p.is_file():
            print(f"ERROR: --input-wav tidak ada: {p}", flush=True)
            return 2
    engine = Engine(server=server, bus=bus, model=args.model, preset=args.preset,
                    asr_url=f"ws://127.0.0.1:{args.asr_port}", endpoint_silence_s=args.endpoint_silence_s,
                    final_wait_s=args.final_wait_s, vad=args.vad, input_wavs=wavs, mic_device=args.device,
                    save_audio=args.save_audio, audio_dir=logs / "audio", run_tag=tag, versions=_versions(ROOT),
                    intent=intent, source=args.source, hosting=args.hosting, lock_idle_s=args.lock_idle_s,
                    dialogue_book=dialogue_book, idle_end_s=args.idle_end_s,
                    endpoint_hold_s=args.endpoint_hold_s)
    bus.publish({"type": "app_start", "tag": tag, "args": vars(args), "session_log": str(session_log),
                 "public_url": getattr(args, "public_url", None)})  # --public-url: hanya dicatat (dokumentasi)
    bus.publish(engine.config_event())
    engine.set_state("loading", "Loading the speech model")
    print(f"[app] log sesi: {session_log}", flush=True)
    if getattr(args, "public_url", None):
        print(f"[app] URL publik (dicatat saja): {args.public_url}", flush=True)
    print(f"[app] server ASR: {' '.join(server.cmd)}", flush=True)
    url = f"http://127.0.0.1:{args.port}/"
    def on_quit():
        bus.publish({"type": "_close"}, log=False)
        userver.should_exit = True

    userver = uvicorn.Server(uvicorn.Config(create_app(engine, on_quit, hosting=args.hosting, log_dir=logs),
                                            host=args.host, port=args.port, log_level="warning",
                                            timeout_graceful_shutdown=3, ws_ping_interval=None))
    rc = 0
    if hasattr(signal, "SIGBREAK"):  # Ctrl+Break (Windows): uvicorn hanya menangani SIGINT/SIGTERM
        def on_break(_sig, _frm):
            if userver.should_exit:
                userver.force_exit = True
            userver.should_exit = True

        signal.signal(signal.SIGBREAK, on_break)
    try:
        server.start()
        if server.job_error:
            bus.log({"type": "warning", "message": f"Job Object gagal: {server.job_error}"})
        bus.log({"type": "server_spawn", "pid": server.proc.pid, "job_object": server.job is not None})

        def load_intent():  # paralel dengan pemuatan model ASR di proses anak
            intent.load()
            if intent.error:
                bus.log({"type": "intent_load_error", "error": intent.error})
                print(f"[app] ERROR: model intent gagal dimuat: {intent.error}", flush=True)
            else:
                bus.log({"type": "intent_loaded", **intent.load_info})
                print(f"[app] RoBERTa dimuat {intent.load_info['load_total_s']:.2f} s "
                      f"(termasuk warm-up {intent.load_info['warmup_s']:.2f} s)", flush=True)

        threading.Thread(target=load_intent, daemon=True, name="intent-load").start()
        engine.start_health()

        def opener():
            while not userver.started and not userver.should_exit:
                time.sleep(0.1)
            if userver.started:
                print(f"[app] UI: {url}  (Ctrl+C atau tombol Quit untuk keluar)", flush=True)
                if not args.no_browser:
                    webbrowser.open(url)

        threading.Thread(target=opener, daemon=True).start()
        userver.run()
    except KeyboardInterrupt:
        pass
    except Exception as e:  # noqa: BLE001
        print(f"[app] ERROR: {type(e).__name__}: {e}", flush=True)
        rc = 1
    finally:
        print("[app] mematikan: sesi, server ASR, backend ...", flush=True)
        engine.shutdown()
        bus.publish({"type": "_close"}, log=False)
        res = server.stop()
        res["tasklist_server_pid"] = _tasklist_has(res.get("pid"))
        res["asr_server_processes_left"] = find_processes("asr_server.server")
        bus.publish({"type": "shutdown", **res, "t_app_s": round(time.perf_counter() - t_app0, 3)})
        print(f"[app] server ASR pid={res.get('pid')} masih ada={res['tasklist_server_pid']} "
              f"port {args.asr_port} bebas={res['port_free']} "
              f"proses asr_server tersisa={len(res['asr_server_processes_left'])}", flush=True)
        bus.close()
    return rc


def make_intent_service(args):
    """ReplyBook (validasi replies.json terhadap label_mapping.json) + IntentService; None bila tidak valid."""
    from .intent import IntentService
    from .replies import ReplyBook, ReplyConfigError

    try:
        book = ReplyBook.load(Path(args.replies))
    except ReplyConfigError as e:
        print(f"[app] ERROR: template balasan tidak valid, aplikasi tidak dijalankan.\n{e}", flush=True)
        return None
    if not 0.0 <= args.confidence_threshold <= 1.0:
        print(f"[app] ERROR: --confidence-threshold harus 0..1, dapat {args.confidence_threshold}", flush=True)
        return None
    return IntentService(book, threshold=args.confidence_threshold, echo_number=args.echo_number,
                         threads=args.intent_threads)


def make_dialogue_book(args, book):
    """(ok, DialogueBook | None). None = percakapan lanjutan mati (--no-dialogue, atau replies.json tanpa bagian
    "dialogue"); ok False bila bagian itu ada tetapi tidak valid (aplikasi tidak dijalankan)."""
    from .dialogue import DialogueBook
    from .replies import ReplyConfigError

    if not args.dialogue:
        return True, None
    try:
        return True, DialogueBook.load(Path(args.replies), book)
    except ReplyConfigError as e:
        print(f"[app] ERROR: bagian dialogue di template balasan tidak valid, aplikasi tidak dijalankan.\n{e}",
              flush=True)
        return False, None


def _tasklist_has(pid) -> bool | None:
    import subprocess
    import sys

    if pid is None or sys.platform != "win32":
        return None
    r = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH", "/FO", "CSV"], capture_output=True, text=True,
                       check=False)
    return f'"{pid}"' in r.stdout
