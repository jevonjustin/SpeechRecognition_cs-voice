"""Replay WAV (float32 mono 16 kHz) ke server lewat TurnSession dalam waktu nyata (jadwal absolut)."""
from __future__ import annotations

import time

import numpy as np

from .session import TurnSession
from .vad import SAMPLE_RATE


def sleep_until(t_abs: float) -> None:
    while True:
        d = t_abs - time.perf_counter()
        if d <= 0:
            return
        time.sleep(min(d, 0.005) if d < 0.02 else d - 0.01)


def replay_wave(url: str, wave: np.ndarray, *, chunk_ms: int = 100, tail_silence_s: float | None = None,
                native_wait_s: float = 0.0, ready_timeout: float = 60.0, options: dict | None = None,
                session_kw: dict | None = None) -> dict:
    """Satu utterance = satu koneksi. Chunk k dikirim pada t0 + k*chunk_ms.

    Setelah WAV habis, hening nol dikirim (maks tail_silence_s; default T + final_wait_s + 0.5 + native_wait_s) supaya
    endpointing bisa terpicu. Pengiriman berhenti begitu WAV selesai, semua giliran final, tidak ada ucapan
    tertunda, dan (bila native_wait_s > 0) komit native giliran terakhir teramati atau native_wait_s berlalu
    sejak final terakhir. Return dict: session (TurnSession tertutup), turns, t0, t_wav_end, t_wall0, dll.
    """
    kw = dict(session_kw or {})
    sess = TurnSession(url, options, ready_timeout=ready_timeout, **kw)
    if tail_silence_s is None:
        tail_silence_s = sess.endpoint_silence_s + sess.final_wait_s + 0.5 + native_wait_s
    out = {"error": "", "tail_silence_s": tail_silence_s, "t_wall0": time.perf_counter(), "send_lag_max_s": 0.0}
    chunk_n = int(SAMPLE_RATE * chunk_ms / 1000)
    dt = chunk_ms / 1000.0
    wave = np.ascontiguousarray(wave, dtype="<f4")
    n_wav = max(1, -(-len(wave) // chunk_n))
    n_tail = round(tail_silence_s * 1000 / chunk_ms)
    zeros = np.zeros(chunk_n, dtype="<f4")
    t0 = t_wav_end = t_stop = None
    try:
        out["ready_s"] = sess.connect()
        t0 = time.perf_counter()
        for k in range(n_wav + n_tail):
            sleep_until(t0 + k * dt)
            out["send_lag_max_s"] = max(out["send_lag_max_s"], time.perf_counter() - (t0 + k * dt))
            if k < n_wav:
                sess.feed(wave[k * chunk_n:(k + 1) * chunk_n])
                if k == n_wav - 1:
                    t_wav_end = time.perf_counter()
            else:
                sess.feed(zeros)
                if _done(sess, native_wait_s):
                    break
            if sess.closed_by_server:
                out["error"] = "server closed connection"
                break
        t_stop = time.perf_counter()
        sess.finish()
        sess.wait_turns(sess.final_wait_s + 1.0)
        # beri kesempatan komit native (tanpa mengirim audio baru) hanya lewat native_wait_s di _done()
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"
        t_stop = t_stop or time.perf_counter()
    finally:
        sess.close(send_eoa=not sess.closed_by_server)
    out.update({"session": sess, "turns": sess.turns, "t0": t0, "t_wav_end": t_wav_end, "t_stop": t_stop,
                "wall_s": time.perf_counter() - out["t_wall0"],
                "n_msgs": len(sess.msgs)})
    return out


def _done(sess: TurnSession, native_wait_s: float) -> bool:
    if sess.pending() or not sess.turns:
        return False
    last = sess.turns[-1]
    if native_wait_s <= 0:
        return True
    if last.t_native_commit is not None:
        return True
    return last.t_final is not None and time.perf_counter() - last.t_final >= native_wait_s
