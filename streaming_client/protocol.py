"""Protokol klien WhisperLive (f26bdd5) tanpa mengimpor whisper_live.

Opsi awal JSON sama dengan yang dikirim StreamingTranscriptionClient -> Client.on_open (client.py:362-384)
pada live_transcribe.py aplikasi: lang="en", use_vad=True, no_speech_thresh=0.45, same_output_threshold=10
(client.py:1047), send_last_n_segments=10, dst. Audio: float32 little-endian mono 16 kHz, biner.
"""
from __future__ import annotations

import json
import threading
import time
import uuid

END_OF_AUDIO = b"END_OF_AUDIO"

CLIENT_OPTIONS = {
    "language": "en", "task": "transcribe", "model": "base.en", "use_vad": True,
    "send_last_n_segments": 10, "no_speech_thresh": 0.45, "clip_audio": False,
    "same_output_threshold": 10, "enable_translation": False, "target_language": "fr",
    "hotwords": None, "enable_diarization": False, "max_speakers": 10, "known_speakers": [],
    "word_timestamps": False, "initial_prompt": None, "vad_parameters": None,
}


def connect_and_ready(url: str, opts: dict, ready_timeout: float = 60.0):
    """Buka websocket, kirim opsi awal, tunggu SERVER_READY. Return (ws, ready_s, uid).

    ready_s = detik dari awal koneksi sampai SERVER_READY (termasuk percobaan ulang bila server WAIT).
    """
    import websocket

    t0 = time.perf_counter()
    for attempt in range(6):
        ws = websocket.create_connection(url, timeout=10)
        uid = str(uuid.uuid4())
        ws.send(json.dumps({"uid": uid, **opts}))
        ws.settimeout(0.5)
        deadline = time.perf_counter() + ready_timeout
        status = None
        while time.perf_counter() < deadline:
            try:
                raw = ws.recv()
            except websocket.WebSocketTimeoutException:
                continue
            except websocket.WebSocketConnectionClosedException:
                status = "closed"
                break
            if not raw:
                status = "closed"
                break
            m = json.loads(raw)
            if m.get("uid") != uid:
                continue
            if m.get("status") == "WAIT":
                status = "wait"
                break
            if m.get("status") == "ERROR":
                ws.close()
                raise RuntimeError(f"server ERROR: {m.get('message')}")
            if m.get("message") == "SERVER_READY":
                return ws, time.perf_counter() - t0, uid
        ws.close()
        if status in ("wait", "closed"):
            time.sleep(0.5 * (attempt + 1))
            continue
        raise TimeoutError("SERVER_READY tidak diterima")
    raise RuntimeError("server tidak menerima koneksi (WAIT/closed berulang)")


def reader_loop(ws, on_message, stop: threading.Event) -> None:
    """Thread penerima: panggil on_message(t_perf, dict) untuk tiap pesan; {"_event": "closed"} saat tutup."""
    import websocket

    ws.settimeout(0.25)
    while not stop.is_set():
        try:
            raw = ws.recv()
        except websocket.WebSocketTimeoutException:
            continue
        except Exception:  # noqa: BLE001  (koneksi ditutup/error)
            on_message(time.perf_counter(), {"_event": "closed"})
            return
        t = time.perf_counter()
        if raw is None or raw == "":
            on_message(t, {"_event": "closed"})
            return
        try:
            m = json.loads(raw)
        except ValueError:
            m = {"_event": "unparsed", "raw": str(raw)[:200]}
        on_message(t, m)
