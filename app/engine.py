"""Mesin aplikasi: status, sesi streaming (streaming_client.TurnSession), event ke browser, log JSONL.

Status: loading -> ready -> listening -> finalizing -> stopped (-> listening lagi) ; error (dari mana saja).

Latency per giliran (detik), dihitung dari field Turn milik streaming_client; a0 = jangkar sampel ke-0 (audio.py):
  first_partial_s = t_first_partial - (a0 + speech_start_s)   partial pertama sejak AWAL UCAPAN (VAD klien)
  final_s         = t_final         - (a0 + speech_end_s)     final sejak AKHIR UCAPAN (VAD klien), sudah termasuk
                                                              hening endpoint 0,8 s dan tunggu server
  first_partial_from_stream_s = t_first_partial - a0          definisi eval_streaming (t_first_partial_s)
  first_partial_before_end    = t_first_partial < a0 + speech_end_s

Tahap B (intent + balasan): setiap final -> event intent_start (UI "thinking...") -> worker intent tunggal
(IntentService.respond: text_norm -> RoBERTa -> template) -> event reply. Waktu:
  inference_ms      = tokenisasi + forward + softmax RoBERTa (perf_counter)
  intent_wait_ms    = mulai job intent - t_final (antre di worker)
  total_response_s  = t_reply - (a0 + speech_end_s)      akhir ucapan (VAD klien) -> event reply dikirim ke UI
                      = final_s + intent_wait + inference + template; kirim WebSocket lokal + render browser
                      tidak termasuk (tidak bisa diukur dengan jam backend)

Percakapan lanjutan demo (app/dialogue/; --no-dialogue mematikan): satu Dialogue per sesi mengubah balasan sebelum
event reply (tanya nomor pesanan, kartu pesanan demo, simulasi agen). reply.end_session (goodbye) mengakhiri sesi;
sesi juga berakhir sendiri setelah idle_end_s tanpa ucapan. Alasan berakhir dikirim di status "stopped" (reason).
"""
from __future__ import annotations

import asyncio
import concurrent.futures as cf
import contextlib
import json
import math
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from streaming_client import CLIENT_OPTIONS, TurnSession

from .audio import SAMPLE_RATE, BrowserSource, MicSource, SourceError, WavSource
from .itn import normalize as itn_normalize
from .textfilter import clean_asr_text

STATES = ("loading", "ready", "listening", "finalizing", "stopped", "error")
BUSY_MESSAGE = "The assistant is in use, please try again in a few minutes"
# event yang berisi isi sesi (teks, level, balasan, mute): pada sumber browser hanya dikirim ke tab pemilik sesi
SESSION_EVENT_TYPES = frozenset({"turn", "partial", "final", "turn_endpoint", "intent_start", "reply", "typed_reply",
                                 "level", "session_start", "session_stop", "mute"})


class EventBus:
    """Broadcast thread-safe ke subscriber asyncio (WebSocket) + tulis JSONL."""

    def __init__(self, log_path: Path, t_app0: float):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._logf = open(self.log_path, "a", encoding="utf-8")  # noqa: SIM115
        self._lock = threading.Lock()
        self._subs: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = []
        self.t_app0 = t_app0
        self.snapshot: dict = {"config": None, "status": None, "turns": {}, "mute": None}

    def subscribe(self, loop, q, filt=None) -> dict:
        """filt(evt) -> evt yang dikirim ke subscriber ini, atau None (tidak dikirim). Default: semua event."""
        with self._lock:
            self._subs.append((loop, q, filt))
            return json.loads(json.dumps(self.snapshot, default=str))

    def unsubscribe(self, q) -> None:
        with self._lock:
            self._subs = [s for s in self._subs if s[1] is not q]

    def log(self, evt: dict) -> None:
        rec = {"t_mono": round(time.perf_counter(), 6), "t_rel": round(time.perf_counter() - self.t_app0, 4),
               "wall": datetime.now().isoformat(timespec="milliseconds"), **evt}
        with self._lock:
            if self._logf is not None:
                self._logf.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                self._logf.flush()

    def publish(self, evt: dict, log: bool = True) -> None:
        if log:
            self.log(evt)
        with self._lock:
            t = evt.get("type")
            if t == "config":
                self.snapshot["config"] = evt
            elif t == "status":
                self.snapshot["status"] = evt
            elif t == "mute":
                self.snapshot["mute"] = evt
            elif t in ("turn", "partial", "final", "turn_endpoint", "intent_start", "reply"):
                key = f"{evt.get('session')}:{evt.get('turn')}"
                self.snapshot["turns"].setdefault(key, {}).update(evt)
            subs = list(self._subs)
        for loop, q, filt in subs:
            out = evt
            if filt is not None:
                try:
                    out = filt(evt)
                except Exception:  # noqa: BLE001  (filter subscriber tidak boleh mematikan publisher)
                    out = None
            if out is None:
                continue
            with contextlib.suppress(RuntimeError):  # loop sudah ditutup
                loop.call_soon_threadsafe(q.put_nowait, out)

    def close(self) -> None:
        with self._lock:
            if self._logf is not None:
                self._logf.close()
                self._logf = None


# Kata terakhir partial yang menandakan kalimat belum selesai ("i want ...", "my order number is ..."): endpoint
# menunggu endpoint_hold_s lebih lama supaya jeda di tengah kalimat tidak memotong giliran.
HOLD_WORDS = frozenset({"a", "an", "the", "my", "your", "i", "im", "to", "and", "or", "but", "for", "of", "with",
                        "about", "want", "need", "like", "is", "am", "are", "was", "can", "could", "would", "please",
                        "number", "um", "uh"})


def _r(x, n=3):
    return None if x is None else round(float(x), n)


class Engine:
    def __init__(self, *, server, bus: EventBus, model: str, preset: str, asr_url: str,
                 endpoint_silence_s: float = 0.8, final_wait_s: float = 3.0, vad: str = "silero",
                 input_wavs: list[Path] | None = None, mic_device=None, save_audio: bool = False,
                 audio_dir: Path | None = None, run_tag: str = "", versions: dict | None = None, intent=None,
                 source: str = "mic", hosting: bool = False, lock_idle_s: float = 180.0, dialogue_book=None,
                 idle_end_s: float = 0.0, endpoint_hold_s: float = 0.0):
        self.server, self.bus = server, bus
        self.model, self.preset, self.asr_url = model, preset, asr_url
        self.endpoint_silence_s, self.final_wait_s, self.vad = endpoint_silence_s, final_wait_s, vad
        self.endpoint_hold_s = endpoint_hold_s  # tambahan hening bila partial berakhir dengan kata gantung
        self.input_wavs = [Path(p) for p in (input_wavs or [])]
        self.mic_device = mic_device
        self.save_audio, self.audio_dir, self.run_tag = save_audio, audio_dir, run_tag
        self.versions = versions or {}
        self.state = "loading"
        self.message = ""
        self.session_index = 0
        self._wav_cursor = 0
        self._lock = threading.RLock()
        self._stop_req = threading.Event()
        self._shutdown = threading.Event()
        self._worker: threading.Thread | None = None
        self._health: threading.Thread | None = None
        self._last_level_log = 0.0
        self._level_acc: list[float] = []
        self.intent = intent  # app.intent.IntentService (Tahap B)
        self._intent_pool = cf.ThreadPoolExecutor(max_workers=1, thread_name_prefix="intent")
        self._replies: dict[tuple[int, int], dict] = {}
        # sumber: "wav" bila --input-wav, selain itu "mic" (sounddevice di proses ini) atau "browser" (WebSocket)
        self.source = "wav" if self.input_wavs else source
        self.hosting = hosting
        # kunci satu pengguna (sumber browser): tab pemilik + waktu aktivitas terakhir (Start/Stop/frame audio)
        self.lock_idle_s = lock_idle_s
        self.lock_owner: str | None = None
        self._lock_t = 0.0
        self._session_owner: dict[int, str] = {}
        self._browser_src: BrowserSource | None = None
        self._rtt: dict[int, list[float]] = {}
        # mute (tombol UI): selama aktif, audio sesi diganti nol sebelum ke ASR/simpan; reset di setiap Start
        self.muted = False
        self._mute_t = 0.0
        self._dialog = None      # Dialogue sesi yang sedang berjalan (ketikan dari kotak input masuk ke sini)
        self._typed_t = 0.0      # ketikan terakhir: dihitung aktif untuk idle_end_s
        # percakapan lanjutan demo (app/dialogue/; None = mati) dan akhir sesi otomatis
        self.dialogue_book = dialogue_book
        self.idle_end_s = idle_end_s  # sesi berakhir setelah N detik tanpa ucapan (0 = tidak pernah)
        self._end_reason: str | None = None  # alasan sesi berakhir, dikirim di status "stopped" (reason)

    # ------------------------------------------------------------------ status
    def config_event(self) -> dict:
        return {"type": "config", "model": self.model, "preset": self.preset, "asr_url": self.asr_url,
                "endpoint_silence_s": self.endpoint_silence_s, "endpoint_hold_s": self.endpoint_hold_s,
                "final_wait_s": self.final_wait_s, "vad": self.vad,
                "source": self.source, "hosting": self.hosting, "lock_idle_s": self.lock_idle_s,
                "idle_end_s": self.idle_end_s,
                "dialogue": self.dialogue_book.config() if self.dialogue_book is not None else None,
                "input_wavs": [str(p) for p in self.input_wavs], "save_audio": self.save_audio,
                "client_options": CLIENT_OPTIONS, "versions": self.versions, "server_cmd": self.server.cmd,
                "server_log": str(self.server.log_path),
                "intent": self.intent.config() if self.intent is not None else None}

    def set_state(self, state: str, message: str = "", **extra) -> None:
        assert state in STATES, state
        with self._lock:
            if self.state == "error" and state != "error":
                return  # error bersifat final sampai aplikasi dimulai ulang
            self.state, self.message = state, message
        self.bus.publish({"type": "status", "state": state, "message": message, "session": self.session_index,
                          **extra})

    def start_health(self) -> None:
        self._health = threading.Thread(target=self._health_loop, daemon=True, name="health")
        self._health.start()

    def _health_loop(self) -> None:
        closed_since = None
        while not self._shutdown.is_set():
            if not self.server.alive():
                if self.state != "error":
                    self._stop_req.set()
                    self.set_state("error", f"The speech server stopped (exit code {self.server.returncode()}). "
                                            f"See {self.server.log_path}")
            elif self.state == "loading":
                if self.intent is not None and self.intent.error:
                    self._stop_req.set()
                    self.set_state("error", f"The intent model (RoBERTa) failed to load: {self.intent.error}")
                elif self.server.is_ready() and (self.intent is None or self.intent.ready.is_set()):
                    load_s = self.server.t_ready - self.server.t_spawn
                    il = self.intent.load_info if self.intent is not None else {}
                    msg = f"Models loaded (ASR {load_s:.1f} s"
                    msg += f", RoBERTa {il['load_total_s']:.1f} s)" if il else ")"
                    self.set_state("ready", msg, server_load_s=round(load_s, 3),
                                   intent_load_s=il.get("load_total_s"))
            else:
                from .proc import port_open

                if not port_open(self.server.port):
                    closed_since = closed_since or time.perf_counter()
                    if time.perf_counter() - closed_since > 2.0 and self.state != "error":
                        self._stop_req.set()
                        self.set_state("error", f"Speech server port {self.server.port} is closed")
                else:
                    closed_since = None
            self._shutdown.wait(0.5)

    # ------------------------------------------------------------------ kunci satu pengguna (sumber browser)
    def lock_holder(self) -> str | None:
        """Pemilik kunci yang masih berlaku. Kunci lepas sendiri setelah lock_idle_s tanpa audio/aktivitas bila
        tidak ada sesi berjalan (sesi berjalan diawasi loop sesi, lihat _run_session)."""
        with self._lock:
            if self.lock_owner is None:
                return None
            running = self._worker is not None and self._worker.is_alive()
            if not running and time.perf_counter() - self._lock_t > self.lock_idle_s:
                self._release_lock_locked("idle")
            return self.lock_owner

    def _release_lock_locked(self, reason: str) -> None:
        owner, self.lock_owner = self.lock_owner, None
        if owner is not None:
            self.bus.log({"type": "lock_released", "client": owner, "reason": reason})

    def release_lock(self, client_id: str, reason: str) -> None:
        with self._lock:
            if self.lock_owner != client_id:
                return
            self._release_lock_locked(reason)
            state, msg = self.state, self.message
        # status ulang supaya tab lain yang melihat "busy" diperbarui
        self.bus.publish({"type": "status", "state": state, "message": msg, "session": self.session_index,
                          "lock_released": True})

    def session_owner(self, sidx) -> str | None:
        return self._session_owner.get(sidx)

    def browser_audio(self, client_id: str, data: bytes) -> bool:
        """Frame audio dari tab browser; diterima hanya dari pemilik sesi yang sedang merekam."""
        src = self._browser_src
        if src is None or src.client_id != client_id or src.finished:
            return False
        src.push(data)
        with self._lock:
            self._lock_t = time.perf_counter()
        return True

    def record_rtt(self, client_id: str, rtt_ms: float) -> None:
        sidx = self.session_index
        if self._session_owner.get(sidx) != client_id:
            return
        self._rtt.setdefault(sidx, []).append(float(rtt_ms))
        self.bus.log({"type": "net_rtt", "session": sidx, "client": client_id, "rtt_ms": round(float(rtt_ms), 1)})

    def client_gone(self, client_id: str) -> None:
        """Tab ditutup / WebSocket putus: hentikan sesinya dan lepaskan kunci."""
        with self._lock:
            src = self._browser_src
            if src is not None and src.client_id == client_id and not src.finished:
                self._end_reason = self._end_reason or "tab_closed"
                self._stop_req.set()
        if self.lock_owner == client_id:
            worker = self._worker
            if worker is not None and worker.is_alive():
                worker.join(timeout=10)
            self.release_lock(client_id, "tab_closed")

    # ------------------------------------------------------------------ perintah
    def start(self, client_id: str | None = None, audio_info: dict | None = None) -> dict:
        with self._lock:
            if self.source == "browser":
                if not client_id:
                    return {"ok": False, "error": "Browser mode: start from the web page"}
                holder = self.lock_holder()
                if holder is not None and holder != client_id:
                    return {"ok": False, "in_use": True, "error": BUSY_MESSAGE}
            if self.state not in ("ready", "stopped"):
                return {"ok": False, "error": f"Cannot start while the status is {self.state}"}
            if self._worker is not None and self._worker.is_alive():
                return {"ok": False, "error": "The previous session has not finished yet"}
            if self.source == "browser":
                if self.lock_owner != client_id:
                    self.bus.log({"type": "lock_acquired", "client": client_id})
                self.lock_owner, self._lock_t = client_id, time.perf_counter()
                self._browser_src = BrowserSource(client_id, info=audio_info)
            self.session_index += 1
            if client_id:
                self._session_owner[self.session_index] = client_id
            self._stop_req.clear()
            self.muted = False
            self._end_reason = None
            wav = None
            if self.input_wavs:
                wav = self.input_wavs[self._wav_cursor % len(self.input_wavs)]
                self._wav_cursor += 1
            self._worker = threading.Thread(target=self._run_session, args=(self.session_index, wav), daemon=True,
                                            name=f"session-{self.session_index}")
            self._worker.start()
        return {"ok": True, "session": self.session_index, "wav": str(wav) if wav else None}

    def stop(self, client_id: str | None = None) -> dict:
        with self._lock:
            if self.source == "browser" and self._session_owner.get(self.session_index) != client_id:
                return {"ok": False, "error": "This session belongs to another tab"}
            if self.state != "listening":
                return {"ok": False, "error": f"No active session (status {self.state})"}
            self._end_reason = self._end_reason or "user"
            self._stop_req.set()
            self._lock_t = time.perf_counter()
        return {"ok": True}

    def _end_session(self, sidx: int, reason: str) -> None:
        """Akhiri sesi sidx dari dalam aplikasi (mis. setelah balasan goodbye); diabaikan bila sesi itu sudah
        tidak merekam (sudah dihentikan, atau sesi baru sudah dimulai)."""
        with self._lock:
            if self.session_index != sidx or self.state != "listening" or self._stop_req.is_set():
                return
            self._end_reason = reason
            self._stop_req.set()
            self._lock_t = time.perf_counter()
        self.bus.log({"type": "session_end_request", "session": sidx, "reason": reason})

    def set_mute(self, client_id: str | None, on: bool) -> dict:
        """Mute/unmute sesi yang sedang merekam. Muted: audio tetap mengalir (VAD melihat hening, giliran yang
        sedang berjalan berakhir normal) tetapi isinya nol, jadi ASR tidak mendengar apa pun."""
        on = bool(on)
        with self._lock:
            if self.source == "browser" and self._session_owner.get(self.session_index) != client_id:
                return {"ok": False, "muted": self.muted, "error": "This session belongs to another tab"}
            if self.state != "listening":
                return {"ok": False, "muted": self.muted, "error": f"No active session (status {self.state})"}
            changed = self.muted != on
            if changed:
                self.muted, self._mute_t = on, time.perf_counter()
            sidx = self.session_index
        if changed:
            self.bus.publish({"type": "mute", "session": sidx, "muted": on})
        return {"ok": True, "muted": on}

    def typed_input(self, client_id: str | None, value: str) -> dict:
        """Ketikan dari kotak input (kode HP, alamat, nomor pesanan) untuk langkah dialog yang sedang menunggu."""
        with self._lock:
            if self.source == "browser" and self._session_owner.get(self.session_index) != client_id:
                return {"ok": False, "error": "This session belongs to another tab"}
            if self.state != "listening" or self._dialog is None:
                return {"ok": False, "error": f"No active conversation (status {self.state})"}
            sidx, dialog = self.session_index, self._dialog
            self._typed_t = time.perf_counter()
        self._intent_pool.submit(self._typed_job, sidx, dialog, str(value)[:200])
        return {"ok": True}

    def _typed_job(self, sidx: int, dialog, value: str) -> None:
        try:
            r = dialog.respond_typed(value)
        except Exception as e:  # noqa: BLE001  (dialog gagal: sesi jalan terus)
            self.bus.log({"type": "typed_error", "session": sidx, "error": f"{type(e).__name__}: {e}"})
            return
        if r is None:
            return
        # ketikan bisa berisi alamat: tidak masuk log sesi; log hanya mencatat langkahnya
        self.bus.publish({"type": "typed_reply", "session": sidx, "reply": r}, log=False)
        self.bus.log({"type": "typed_reply", "session": sidx, "step": (r.get("dialogue") or {}).get("step"),
                      "template_id": r.get("template_id")})
        self._typed_t = time.perf_counter()

    def shutdown(self, timeout: float = 8.0) -> None:
        self._stop_req.set()
        if self._worker is not None:
            self._worker.join(timeout=timeout)
        self._shutdown.set()
        self._intent_pool.shutdown(wait=True, cancel_futures=True)
        if self._health is not None:
            self._health.join(timeout=2)

    # ------------------------------------------------------------------ sesi
    def _run_session(self, sidx: int, wav: Path | None) -> None:
        pub = self.bus.publish
        emitted_turns, emitted_endpoint, first_partial_sent = set(), set(), set()
        src = None
        sess = None
        saved: list[np.ndarray] = []
        stopped_msg = None
        idle_release = None
        intent_jobs: list[cf.Future] = []
        a0_holder = {"a0": None}
        dialog = None
        if self.dialogue_book is not None and self.intent is not None:
            from .dialogue import Dialogue

            dialog = Dialogue(self.dialogue_book, self.intent.book)  # konteks percakapan hanya untuk sesi ini
        self._dialog = dialog

        def a0():
            return a0_holder["a0"] if a0_holder["a0"] is not None else (src.t_audio0 if src is not None else None)

        def on_partial(text, _info):
            text = clean_asr_text(text)
            if not text:
                return  # partial halusinasi: jangan tampilkan
            t = next((x for x in reversed(sess.turns) if x.status == "open" and x.t_endpoint is None), None)
            if t is None:
                return
            evt = {"type": "partial", "session": sidx, "turn": t.index, "text": text}
            base = a0()
            if t.t_first_partial is not None and t.index not in first_partial_sent and base is not None:
                first_partial_sent.add(t.index)
                evt["first_partial_s"] = _r(t.t_first_partial - (base + t.speech_start_s))
            pub(evt)

        def on_final(text, info):
            raw = text
            ss, se = info.get("speech_start_s"), info.get("speech_end_s")
            text = clean_asr_text(text, speech_s=se - ss if ss is not None and se is not None else None)
            if raw and not text:
                self.bus.log({"type": "hallucination_dropped", "session": sidx, "turn": info["index"], "text": raw})
            norm = itn_normalize(text)  # angka lisan -> digit, "e mail" -> email (app/itn.py)
            if norm != text:
                self.bus.log({"type": "itn", "session": sidx, "turn": info["index"], "before": text, "after": norm})
                text = norm
            pub({"type": "final", "session": sidx, "turn": info["index"], "text": text, "status": info["status"],
                 "final_trigger": info["final_trigger"], "latency": self._latency(info, a0())})
            if self.intent is not None:
                pub({"type": "intent_start", "session": sidx, "turn": info["index"], "intent_pending": True})
                intent_jobs.append(self._intent_pool.submit(self._intent_job, sidx, text, info, a0(), dialog))

        try:
            app_options = {**CLIENT_OPTIONS, "no_speech_thresh": 0.35}  # default 0.45; lebih kecil = lebih ketat
            sess = TurnSession(self.asr_url, app_options, endpoint_silence_s=self.endpoint_silence_s,
                               final_wait_s=self.final_wait_s, vad=self.vad, on_partial=on_partial,
                               on_final=on_final,
                               vad_threshold=0.6,   # default 0.5: suara pelan/berisik tidak langsung dianggap ucapan
                               min_speech_s=0.3,    # default 0.25; 0.4 terlalu ketat untuk "hi"
                               # kalimat yang menggantung ("i want ...", "my order number is ...") ditunggu lebih lama
                               endpoint_hold_s=self.endpoint_hold_s, hold_words=HOLD_WORDS)
            ready_s = sess.connect()
            if wav is not None:
                src = WavSource(wav, tail_silence_s=self.endpoint_silence_s + self.final_wait_s + 0.5)
            elif self.source == "browser":
                src = self._browser_src
            else:
                src = MicSource(device=self.mic_device)
            src.start()
            pub({"type": "session_start", "session": sidx, "connect_ready_s": _r(ready_s, 4),
                 "source": src.describe()})
            self.set_state("listening", "Speak now" if wav is None else f"Replay {wav.name}")
            last_active = time.perf_counter()
            while True:
                if self._stop_req.is_set():
                    break
                # tanpa ucapan selama idle_end_s (hening, muted, atau mic yang ditinggal): sesi diakhiri. Giliran yang
                # masih terbuka atau balasan yang belum selesai dihitung aktif.
                now = time.perf_counter()
                if sess.pending() or any(not f.done() for f in intent_jobs) or now - self._typed_t < 1.0:
                    last_active = now
                elif self.idle_end_s > 0 and now - last_active > self.idle_end_s:
                    self.bus.log({"type": "idle_end", "session": sidx, "idle_s": round(now - last_active, 1)})
                    self._end_reason = "idle"
                    break
                if isinstance(src, BrowserSource) and src.idle_s() > self.lock_idle_s:
                    self.bus.log({"type": "browser_idle_stop", "session": sidx, "idle_s": round(src.idle_s(), 1)})
                    self._end_reason = "no_audio"
                    idle_release = src.client_id
                    break
                # muted terlalu lama = tidak aktif: frame (nol) tetap datang, jadi idle_s() tidak naik; tanpa ini
                # satu tab muted memegang kunci satu pengguna sampai batas sesi server
                if (isinstance(src, BrowserSource) and self.muted
                        and time.perf_counter() - self._mute_t > self.lock_idle_s):
                    self.bus.log({"type": "browser_idle_stop", "session": sidx, "reason": "muted",
                                  "muted_s": round(time.perf_counter() - self._mute_t, 1)})
                    self._end_reason = "muted"
                    idle_release = src.client_id
                    break
                chunk = src.read(0.2)
                if chunk is None:
                    if src.finished and src.q.empty():
                        break
                    sess.poll()
                    continue
                if self.muted:
                    chunk = np.zeros_like(chunk)  # sebelum ASR, meter level, dan --save-audio
                if a0_holder["a0"] is None:
                    a0_holder["a0"] = src.t_audio0
                if self.save_audio:
                    saved.append(chunk)
                sess.feed(chunk)
                self._level(sidx, chunk)
                self._emit_turn_events(sidx, sess, emitted_turns, emitted_endpoint)
                if sess.closed_by_server:
                    raise ConnectionError("the speech server closed the connection")
                if isinstance(src, WavSource) and src.wav_done and not sess.pending() and sess.turns:
                    break  # semua giliran final setelah WAV habis (sama seperti replay_wave._done)
            if self.state == "error":
                return
            self.set_state("finalizing", "Waiting for the final text")
            src.stop()
            sess.finish()
            self._emit_turn_events(sidx, sess, emitted_turns, emitted_endpoint)
            sess.wait_turns(self.final_wait_s + 1.0)
            self._emit_turn_events(sidx, sess, emitted_turns, emitted_endpoint)
            cf.wait(intent_jobs, timeout=15.0)  # balasan semua giliran sebelum session_stop / status Stopped
            pub({"type": "session_stop", "session": sidx, "n_turns": len(sess.turns), "t_audio0": a0(),
                 "source": src.describe(), "net_rtt_ms": self._rtt_stats(sidx),
                 "stream_s": _r(sess.stream_s), "n_msgs": len(sess.msgs),
                 "turn_boundaries_sent": list(sess.boundaries_sent), "boundary_capable": sess.boundary_capable,
                 "mic_warnings": src.warnings[:20], "turns": [self._turn_record(t.info(), a0(), sidx) for t in sess.turns]})
            stopped_msg = f"{len(sess.turns)} turn" + ("" if len(sess.turns) == 1 else "s")  # status Stopped dikirim SETELAH koneksi ditutup (finally)
        except (SourceError, ConnectionError, OSError, RuntimeError, TimeoutError) as e:
            if self.state != "error":
                self.set_state("error", self._error_text(e))
            if sess is not None:
                pub({"type": "session_stop", "session": sidx, "error": str(e),
                     "turns": [self._turn_record(t.info(), a0(), sidx) for t in sess.turns]})
        except Exception as e:  # noqa: BLE001
            self.set_state("error", self._error_text(e))
        finally:
            self._dialog = None
            if src is not None:
                src.stop()
            if sess is not None:
                sess.close(send_eoa=not sess.closed_by_server and self.server.alive())
            if self.save_audio and saved and self.audio_dir is not None:
                self._write_audio(sidx, saved)
            if stopped_msg is not None and self.state != "error":
                # reason: user | goodbye | idle | muted | no_audio | tab_closed | None (WAV habis)
                self.set_state("stopped", stopped_msg, reason=self._end_reason)
            if idle_release is not None:
                self.release_lock(idle_release, "idle_no_audio")

    def _rtt_stats(self, sidx: int) -> dict | None:
        x = sorted(self._rtt.get(sidx) or [])
        if not x:
            return None
        return {"n": len(x), "median": round(x[len(x) // 2], 1), "p90": round(x[min(len(x) - 1, int(0.9 * len(x)))], 1),
                "max": round(x[-1], 1)}

    def _error_text(self, e: Exception) -> str:
        detail = f"{type(e).__name__}: {e}"
        time.sleep(0.3)  # beri waktu proses server benar-benar keluar sebelum diperiksa
        if not self.server.alive():
            return (f"The speech server stopped (exit code {self.server.returncode()}); connection lost ({detail}). "
                    f"See {self.server.log_path}")
        return f"Connection or session failed: {detail}"

    def _emit_turn_events(self, sidx, sess, emitted_turns, emitted_endpoint) -> None:
        for t in list(sess.turns):
            if t.index not in emitted_turns:
                emitted_turns.add(t.index)
                self.bus.publish({"type": "turn", "session": sidx, "turn": t.index,
                                  "speech_start_s": _r(t.speech_start_s)})
            if t.t_endpoint is not None and t.index not in emitted_endpoint:
                emitted_endpoint.add(t.index)
                self.bus.publish({"type": "turn_endpoint", "session": sidx, "turn": t.index,
                                  "speech_end_s": _r(t.speech_end_s), "endpoint_s": _r(t.endpoint_s)})

    @staticmethod
    def _latency(info: dict, a0) -> dict:
        if a0 is None:
            return {}
        ss, se = info.get("speech_start_s"), info.get("speech_end_s")
        tfp, tf, te = info.get("t_first_partial"), info.get("t_final"), info.get("t_endpoint")
        out = {"first_partial_s": _r(tfp - (a0 + ss)) if tfp is not None and ss is not None else None,
               "final_s": _r(tf - (a0 + se)) if tf is not None and se is not None else None,
               "endpoint_delay_s": _r(te - (a0 + se)) if te is not None and se is not None else None,
               "first_partial_from_stream_s": _r(tfp - a0) if tfp is not None else None,
               "first_partial_before_end": (tfp < a0 + se) if tfp is not None and se is not None else None}
        return out

    def _turn_record(self, info: dict, a0, sidx: int | None = None) -> dict:
        keep = ("index", "speech_start_s", "speech_end_s", "endpoint_s", "status", "final_trigger",
                "used_processed_until", "text", "n_partials", "window_floor_s",
                "t_first_partial", "t_endpoint", "t_final")  # t_* = perf_counter mentah (audit)
        rec = {**{k: info.get(k) for k in keep}, "t_audio0": a0, "latency": self._latency(info, a0)}
        if sidx is not None and (sidx, info.get("index")) in self._replies:
            rec["reply"] = self._replies[(sidx, info.get("index"))]
        return rec

    def _intent_job(self, sidx: int, text: str, info: dict, a0, dialog=None) -> None:
        t_job = time.perf_counter()
        try:
            r = self.intent.respond(text)
        except Exception as e:  # noqa: BLE001  (build_reply sudah menangkap error model; ini jaring terakhir)
            book = self.intent.book
            r = {"text_final": text, "reply": book.fallbacks["error"]["reply"], "template_id": "fallbacks.error",
                 "fallback": "error", "error": f"{type(e).__name__}: {e}"}
        r["final_status"] = info.get("status")  # final_timeout + teks kosong = masalah server, bukan user
        r["asr_avg_logprob"] = (info.get("extra") or {}).get("avg_logprob")  # keyakinan ASR (None: server lama)
        if dialog is not None:  # percakapan lanjutan demo; gagal -> balasan satu giliran tetap dikirim
            try:
                r = dialog.respond(text, r)
            except Exception as e:  # noqa: BLE001
                r["dialogue_error"] = f"{type(e).__name__}: {e}"
        t_reply = time.perf_counter()
        se, tf = info.get("speech_end_s"), info.get("t_final")
        r["intent_wait_ms"] = _r((t_job - tf) * 1000) if tf is not None else None
        r["reply_build_ms"] = _r((t_reply - t_job) * 1000)
        r["final_s"] = _r(tf - (a0 + se)) if (tf is not None and se is not None and a0 is not None) else None
        r["total_response_s"] = _r(t_reply - (a0 + se)) if (se is not None and a0 is not None) else None
        r["t_reply"] = round(t_reply, 6)
        rtts = self._rtt.get(sidx)
        r["net_rtt_ms"] = round(rtts[-1], 1) if rtts else None  # round-trip browser <-> backend terakhir
        self._replies[(sidx, info.get("index"))] = r
        self.bus.publish({"type": "reply", "session": sidx, "turn": info.get("index"), "intent_pending": False,
                          "reply": r})
        if r.get("end_session"):  # "goodbye": sesi diakhiri setelah balasan perpisahan terkirim
            self._end_session(sidx, "goodbye")

    def _level(self, sidx: int, chunk: np.ndarray) -> None:
        rms = float(np.sqrt(np.mean(np.square(chunk)))) if len(chunk) else 0.0
        db = 20 * math.log10(max(rms, 1e-6))
        self.bus.publish({"type": "level", "session": sidx, "rms_dbfs": round(db, 1)}, log=False)
        self._level_acc.append(db)
        now = time.perf_counter()
        if now - self._last_level_log >= 1.0:  # log: ringkasan level per ~1 s (bukan 10 event/s)
            self.bus.log({"type": "level_1s", "session": sidx, "rms_dbfs_max": round(max(self._level_acc), 1),
                          "rms_dbfs_mean": round(sum(self._level_acc) / len(self._level_acc), 1),
                          "n": len(self._level_acc)})
            self._level_acc, self._last_level_log = [], now

    def _write_audio(self, sidx: int, chunks: list[np.ndarray]) -> None:
        import soundfile as sf

        self.audio_dir.mkdir(parents=True, exist_ok=True)
        path = self.audio_dir / f"{self.run_tag}_s{sidx}.wav"
        sf.write(str(path), np.concatenate(chunks), SAMPLE_RATE, subtype="PCM_16")
        self.bus.log({"type": "audio_saved", "session": sidx, "path": str(path)})
