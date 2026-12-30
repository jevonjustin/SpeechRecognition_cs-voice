"""TurnSession: klien streaming dengan endpointing sisi klien + aturan final berbasis processed_until_s.

Masalah: WhisperLive baru meng-commit segmen terakhir setelah 12 dekode identik dan END_OF_AUDIO tidak
mem-flush, sehingga teks final tiba ~10-12 s setelah ucapan selesai. Solusi: VAD klien menentukan akhir
ucapan dari audio yang dikirim; final = teks dari pesan server PERTAMA yang sudah memproses audio sampai
akhir ucapan (processed_until_s >= speech_end), tanpa menunggu commit native.

Multi-giliran dalam satu koneksi (aplikasi): server menyimpan audio yang belum di-commit dan, karena vad_filter
membuang hening antargiliran, mendekode giliran baru bersama giliran lama sebagai SATU segmen; penyaringan segmen
per timestamp saja tidak bisa memisahkannya. Maka, begitu giliran k sudah final DAN giliran k+1 sudah dimulai,
klien mengirim frame teks {"type": "turn_boundary", "at_s": b} (b = akhir ucapan giliran k + jeda kecil, selalu
sebelum awal giliran k+1). asr_server memindahkan awal jendela dekodenya ke b sebelum dekode berikutnya dan
menandai setiap pesan dengan window_start_s. Giliran k+1 hanya memakai pesan dengan window_start_s >= b dan
segmen dengan start >= b (window_floor_s). Batas hanya dikirim bila server mendukungnya (pesan memuat
window_start_s) dan hanya bila ada giliran kedua: untuk satu ucapan per koneksi (evaluasi) tidak ada yang berubah.
Frame kontrol dikirim dari thread pemanggil (feed/poll), tidak pernah dari thread penerima.

Dependensi: stdlib, numpy, websocket-client; faster_whisper hanya lazy (VAD silero).
Semua *_s "aliran" = detik audio sejak sampel pertama yang di-feed; *t_* = time.perf_counter().

Pemakaian:
    s = TurnSession("ws://127.0.0.1:9090", on_partial=..., on_final=lambda text, info: ...)
    s.connect()
    for chunk in mic: s.feed(chunk)       # float32 mono 16 kHz, panjang bebas, kecepatan diatur pemanggil
    s.finish(); s.wait_turns(5); s.close()
Callback dipanggil dari thread penerima atau thread pemanggil feed(); jangan blokir lama di dalamnya.
"""
from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from .protocol import CLIENT_OPTIONS, END_OF_AUDIO, connect_and_ready, reader_loop
from .vad import SAMPLE_RATE, Endpointer, make_vad


@dataclass
class Turn:
    index: int
    speech_start_s: float
    speech_end_s: float | None = None        # akhir ucapan terdeteksi (waktu aliran)
    endpoint_s: float | None = None          # waktu aliran saat hening >= T terpenuhi
    t_endpoint: float | None = None          # perf_counter saat endpoint terdeteksi
    t_first_partial: float | None = None     # perf_counter pesan pertama dengan teks tak kosong untuk giliran ini
    t_final: float | None = None
    t_native_commit: float | None = None     # pesan pertama yang segmen penutup ucapannya completed
    status: str = "open"                     # open | ok | final_timeout
    final_trigger: str = ""                  # processed_until | fallback_segment_end | timeout | closed
    used_processed_until: bool | None = None
    text: str = ""
    final_msg_index: int | None = None
    # pesan qualifying pertama KAPAN PUN tiba (juga setelah final_timeout, selama koneksi terbuka); tidak memengaruhi final
    t_cover: float | None = None             # max(waktu terima, t_endpoint)
    cover_text: str | None = None
    cover_msg_index: int | None = None
    n_partials: int = 0
    # multi-giliran: batas jendela server untuk giliran ini (None = giliran pertama / server tanpa dukungan)
    window_floor_s: float | None = None
    extra: dict = field(default_factory=dict)

    def info(self) -> dict:
        return asdict(self)


def segs_text(segs: list[dict]) -> str:
    """Dedup (start,end,text) + strip + ' '.join, seperti StreamingTranscriptionClient/aplikasi."""
    seen, out = set(), []
    for s in segs:
        key = (s.get("start"), s.get("end"), s.get("text"))
        if key in seen:
            continue
        seen.add(key)
        t = str(s.get("text", "")).strip()
        if t:
            out.append(t)
    return " ".join(out).strip()


def _f(x, default=0.0) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


class TurnSession:
    def __init__(self, url: str, options: dict | None = None, *, endpoint_silence_s: float = 0.8,
                 final_wait_s: float = 3.0, vad="silero", vad_threshold: float = 0.5,
                 min_speech_s: float = 0.25, segment_tol_s: float = 0.5, fallback_tol_s: float = 0.5,
                 ready_timeout: float = 60.0, on_partial=None, on_final=None, clock=time.perf_counter,
                 endpoint_hold_s: float = 0.0, hold_words=frozenset()):
        self.url = url
        self.options = dict(CLIENT_OPTIONS if options is None else options)
        self.endpoint_silence_s = endpoint_silence_s
        self.final_wait_s = final_wait_s
        self.segment_tol_s = segment_tol_s
        self.fallback_tol_s = fallback_tol_s
        self.ready_timeout = ready_timeout
        self.on_partial, self.on_final = on_partial, on_final
        self._clock = clock
        # endpoint adaptif (aplikasi live): partial terakhir berakhir dengan kata di hold_words -> tunggu
        # endpoint_hold_s lagi. Default 0 = perilaku lama (evaluasi tidak berubah).
        self.hold_words = frozenset(hold_words)
        self.endpointer = Endpointer(make_vad(vad, vad_threshold), endpoint_silence_s, min_speech_s,
                                     hold_s=endpoint_hold_s, hold_fn=self._sentence_hanging)
        self.turns: list[Turn] = []
        self.msgs: list[tuple[float, dict]] = []
        self.ready_s: float | None = None
        self.t_first_audio: float | None = None
        self.n_samples = 0
        self.closed_by_server = False
        self._ws = None
        self._stop = threading.Event()
        self._rd = None
        self._lock = threading.RLock()
        self._open_turn: Turn | None = None   # giliran yang ucapannya sedang berjalan
        self._last_partial = ""
        self.boundary_capable = False         # server mengirim window_start_s (asr_server dengan turn_boundary)
        self._boundary_queue: list[float] = []
        self.boundaries_sent: list[float] = []

    def _sentence_hanging(self) -> bool:
        """True bila partial giliran yang sedang berjalan berakhir dengan kata gantung ("i want", "to")."""
        words = re.findall(r"[a-z']+", self._last_partial.lower().replace("'", ""))
        return bool(words) and words[-1] in self.hold_words

    # ------------------------------------------------------------ koneksi
    def connect(self) -> float:
        self._ws, self.ready_s, _uid = connect_and_ready(self.url, self.options, self.ready_timeout)
        self._rd = threading.Thread(target=reader_loop, args=(self._ws, self._on_message, self._stop),
                                    daemon=True)
        self._rd.start()
        return self.ready_s

    @property
    def stream_s(self) -> float:
        return self.n_samples / SAMPLE_RATE

    # ------------------------------------------------------------ audio masuk
    def feed(self, chunk: np.ndarray) -> None:
        """Kirim chunk float32 ke server lalu jalankan VAD/endpointing/timeout."""
        chunk = np.ascontiguousarray(chunk, dtype="<f4")
        if self._ws is None:
            raise RuntimeError("connect() dulu")
        self._flush_boundaries()
        self._ws.send_binary(chunk.tobytes())
        now = self._clock()
        if self.t_first_audio is None:
            self.t_first_audio = now
        self.n_samples += len(chunk)
        self._handle_events(self.endpointer.push(chunk), now)
        self.poll()

    def finish(self) -> None:
        """Akhir aliran: tutup giliran yang masih terbuka (endpoint = akhir aliran)."""
        with self._lock:
            ev = self.endpointer.force_end(self.stream_s)
        if ev is not None:
            self._handle_events([ev], self._clock())
        self.poll()

    def _handle_events(self, events, now: float) -> None:
        for ev in events:
            with self._lock:
                if ev.kind == "start":
                    t = Turn(index=len(self.turns), speech_start_s=ev.speech_start_s)
                    self.turns.append(t)
                    self._open_turn = t
                    self._last_partial = ""
                    self._plan_boundaries()
                else:
                    t = self._open_turn
                    if t is None:
                        continue
                    t.speech_end_s, t.endpoint_s, t.t_endpoint = ev.speech_end_s, ev.endpoint_s, now
                    self._open_turn = None
                    self._scan_stored(t)
                    self._try_finalize(t, now)

    # ------------------------------------------------------------ batas giliran (multi-giliran)
    BOUNDARY_PAD_S = 0.3   # batas = akhir ucapan giliran sebelumnya + min(0.3 s, separuh jeda)
    FLOOR_EPS_S = 0.01

    def _needs_floor(self, t: Turn) -> bool:
        return t.index > 0 and self.boundary_capable

    def _plan_boundaries(self) -> None:
        """Pemanggil memegang self._lock. Giliran k+1 mendapat batas begitu giliran k selesai (final/timeout)."""
        if not self.boundary_capable:
            return
        for prev, nxt in zip(self.turns, self.turns[1:]):
            if nxt.window_floor_s is not None or prev.status == "open" or prev.speech_end_s is None:
                continue
            gap = max(0.0, nxt.speech_start_s - prev.speech_end_s)
            nxt.window_floor_s = round(prev.speech_end_s + min(self.BOUNDARY_PAD_S, gap / 2), 3)
            self._boundary_queue.append(nxt.window_floor_s)

    def _flush_boundaries(self) -> None:
        """Kirim frame turn_boundary yang antre; hanya dari thread pemanggil (feed/poll)."""
        with self._lock:
            q, self._boundary_queue = self._boundary_queue, []
        for at in q:
            self._ws.send(json.dumps({"type": "turn_boundary", "at_s": at}))
            self.boundaries_sent.append(at)

    def _usable(self, t: Turn, m: dict) -> bool:
        """Pesan boleh dipakai giliran t? Giliran pertama / server lama: selalu (perilaku asli)."""
        if not self._needs_floor(t):
            return True
        if t.window_floor_s is None:
            return False  # giliran sebelumnya belum final: jendela server masih memuat audionya
        return _f(m.get("window_start_s"), -1.0) >= t.window_floor_s - self.FLOOR_EPS_S

    # ------------------------------------------------------------ pesan server
    def _relevant(self, t: Turn, segs: list[dict]) -> list[dict]:
        hi = t.endpoint_s if t.endpoint_s is not None else float("inf")
        out = [s for s in segs if _f(s.get("end")) > t.speech_start_s - self.segment_tol_s
               and _f(s.get("start")) < hi]
        if t.window_floor_s is not None:  # buang segmen lama (commit sebelum batas) yang melintasi batas
            out = [s for s in out if _f(s.get("start")) >= t.window_floor_s - self.FLOOR_EPS_S]
        return out

    def _on_message(self, t_arr: float, m: dict) -> None:
        cb = None
        with self._lock:
            idx = len(self.msgs)
            self.msgs.append((t_arr, m))
            if m.get("_event") == "closed":
                self.closed_by_server = True
            segs = m.get("segments") if isinstance(m, dict) else None
            if segs is None:
                return
            if not self.boundary_capable and "window_start_s" in m:
                self.boundary_capable = True
                self._plan_boundaries()
            cur = self._open_turn or next((x for x in reversed(self.turns) if x.status == "open"), None)
            if cur is not None and self._usable(cur, m):
                rel = self._relevant(cur, segs)
                txt = segs_text(rel)
                if txt and cur.t_first_partial is None:
                    cur.t_first_partial = t_arr
                if rel and not rel[-1].get("completed", False) and txt:
                    cur.n_partials += 1
                if txt and txt != self._last_partial and cur is self._open_turn:
                    self._last_partial = txt
                    cb = txt
            for t in self.turns:
                if t.t_endpoint is not None:
                    self._check_native(t, t_arr, m)
                    self._check_cover(t, idx, t_arr, m)
                    if t.status == "open":
                        self._try_finalize(t, self._clock(), only_msg=(idx, t_arr, m))
        if cb is not None and self.on_partial:
            self.on_partial(cb, {"stream_s": self.stream_s})

    def _qualifies(self, t: Turn, m: dict):
        """Return (ok, used_processed_until)."""
        segs = m.get("segments")
        if segs is None:
            return False, None
        if not self._usable(t, m):
            return False, None
        pu = m.get("processed_until_s")
        if pu is not None:
            return _f(pu) >= t.speech_end_s - 1e-6, True
        rel = self._relevant(t, segs)
        if not rel:
            return False, False
        return _f(rel[-1].get("end")) >= t.speech_end_s - self.fallback_tol_s, False

    def _scan_stored(self, t: Turn) -> None:
        """Pada saat endpoint: periksa pesan yang sudah ada (urutan kedatangan)."""
        for i, (ta, m) in enumerate(self.msgs):
            if self._relevant_text_started(t, m) and t.t_first_partial is None:
                t.t_first_partial = ta
            self._check_native(t, ta, m)
            self._check_cover(t, i, ta, m)
            if t.status == "open":
                self._try_finalize(t, t.t_endpoint, only_msg=(i, ta, m))

    def _relevant_text_started(self, t: Turn, m: dict) -> bool:
        segs = m.get("segments")
        return bool(segs) and self._usable(t, m) and bool(segs_text(self._relevant(t, segs)))

    def _check_cover(self, t: Turn, idx: int, t_arr: float, m: dict) -> None:
        """Catat pesan qualifying pertama (aturan final yang sama) tanpa batas final_wait_s."""
        if t.t_cover is not None or t.speech_end_s is None or t.t_endpoint is None:
            return
        ok, _used = self._qualifies(t, m)
        if ok:
            t.cover_text = segs_text(self._relevant(t, m["segments"]))
            t.t_cover = max(t_arr, t.t_endpoint)
            t.cover_msg_index = idx

    def _check_native(self, t: Turn, t_arr: float, m: dict) -> None:
        if t.t_native_commit is not None or t.speech_end_s is None:
            return
        segs = m.get("segments")
        if not segs or not self._usable(t, m):
            return
        pu = m.get("processed_until_s")
        if pu is not None and _f(pu) < t.speech_end_s - 1e-6:
            return
        cover = [s for s in self._relevant(t, segs)
                 if _f(s.get("end")) >= t.speech_end_s - self.fallback_tol_s]
        if cover and cover[-1].get("completed", False) and str(cover[-1].get("text", "")).strip():
            t.t_native_commit = t_arr

    def _try_finalize(self, t: Turn, now: float, only_msg=None) -> None:
        """Final bila ada pesan qualifying; atau timeout. Pemanggil memegang self._lock."""
        if t.status != "open" or t.t_endpoint is None:
            return
        if only_msg is not None:
            idx, ta, m = only_msg
            ok, used = self._qualifies(t, m)
            if ok:
                t.text = segs_text(self._relevant(t, m["segments"]))
                if "avg_logprob" in m:  # keyakinan dekode (asr_server); dipakai aplikasi untuk "minta ulang"
                    t.extra["avg_logprob"] = m["avg_logprob"]
                t.used_processed_until = used
                t.final_trigger = "processed_until" if used else "fallback_segment_end"
                t.final_msg_index = idx
                self._complete(t, "ok", max(ta, t.t_endpoint))
                return
        if now - t.t_endpoint >= self.final_wait_s:
            self._timeout(t, now, "timeout")

    def _best_available(self, t: Turn) -> str:
        for _ta, m in reversed(self.msgs):
            segs = m.get("segments")
            if segs and self._usable(t, m):
                return segs_text(self._relevant(t, segs))
        return ""

    def _timeout(self, t: Turn, now: float, trigger: str) -> None:
        t.text = self._best_available(t)
        t.used_processed_until = any("processed_until_s" in m for _ta, m in self.msgs)
        t.final_trigger = trigger
        self._complete(t, "final_timeout", now)

    def _complete(self, t: Turn, status: str, t_final: float) -> None:
        t.status, t.t_final = status, t_final
        self._plan_boundaries()
        cb = self.on_final
        if cb is not None:
            try:
                cb(t.text, t.info())
            except Exception:  # noqa: BLE001, S110  (callback pemakai tidak boleh mematikan sesi)
                pass

    # ------------------------------------------------------------ status
    def poll(self) -> None:
        """Periksa timeout final; dipanggil otomatis oleh feed(). Juga mengirim batas giliran yang antre."""
        if self._ws is not None and self._boundary_queue:
            try:
                self._flush_boundaries()
            except Exception:  # noqa: BLE001, S110  (koneksi putus: ditangani pemanggil lewat closed_by_server)
                pass
        now = self._clock()
        with self._lock:
            for t in self.turns:
                if t.status == "open" and t.t_endpoint is not None and now - t.t_endpoint >= self.final_wait_s:
                    self._timeout(t, now, "timeout")
                elif t.status == "open" and t.t_endpoint is not None and self.closed_by_server:
                    self._timeout(t, now, "closed")

    def pending(self) -> bool:
        """True bila ada giliran/ kandidat ucapan yang belum final."""
        with self._lock:
            return self.endpointer.active or any(t.status == "open" for t in self.turns)

    def wait_turns(self, timeout: float = 5.0) -> bool:
        """Tunggu semua giliran selesai (tanpa feed baru; timeout final tetap diperiksa)."""
        end = self._clock() + timeout
        while self._clock() < end:
            self.poll()
            if not self.pending():
                return True
            time.sleep(0.02)
        self.poll()
        return not self.pending()

    def close(self, send_eoa: bool = True, linger_s: float = 1.0) -> None:
        try:
            if send_eoa and self._ws is not None:
                self._ws.send_binary(END_OF_AUDIO)
                end = self._clock() + linger_s
                while self._clock() < end and not self.closed_by_server:
                    time.sleep(0.02)
        except Exception:  # noqa: BLE001, S110
            pass
        self._stop.set()
        try:
            if self._ws is not None:
                self._ws.close()
        except Exception:  # noqa: BLE001, S110
            pass
        if self._rd is not None:
            self._rd.join(timeout=2)
