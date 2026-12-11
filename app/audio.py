"""Sumber audio: mikrofon (sounddevice), replay WAV dalam waktu nyata, atau browser (frame WebSocket).
Semuanya float32 mono 16 kHz, chunk 100 ms, untuk streaming_client.TurnSession.

Jangkar waktu `t_audio0` = perf_counter yang mewakili sampel ke-0 aliran:
  * replay : saat chunk 0 diserahkan ke pengirim (konvensi yang sama dengan streaming_client.replay_wave /
             eval_streaming: chunk k dikirim pada t0 + k*100 ms).
  * mikrofon: saat callback pertama tiba dikurangi durasi blok pertama (sampel ke-0 direkam satu blok sebelum
             callback). Latensi buffer perangkat (stream.latency) TIDAK dikurangkan; nilainya dicatat di log.
  * browser: saat frame pertama TIBA di backend dikurangi durasi frame itu (konvensi mic). Waktu tangkap di
             browser dan perjalanan jaringan browser -> backend TIDAK termasuk; latency yang dilihat pengguna =
             latency backend + jaringan (round-trip diukur terpisah, event net_rtt).
Pola tangkap mic (RawInputStream 16 kHz, blok 1600, antrean 120 blok, overflow = error) diadaptasi dari
english-live-asr_SpeechRecogAOL/live_transcribe.py.
"""
from __future__ import annotations

import queue
import threading
import time
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
CHUNK_MS = 100
CHUNK_N = SAMPLE_RATE * CHUNK_MS // 1000


class SourceError(RuntimeError):
    pass


class MicSource:
    kind = "mic"

    def __init__(self, device=None, blocksize: int = CHUNK_N, queue_max: int = 120):
        self.device, self.blocksize = device, blocksize
        self.q: queue.Queue = queue.Queue(maxsize=queue_max)
        self.t_audio0: float | None = None
        self.error = ""
        self.warnings: list[str] = []
        self.finished = False
        self.stream = None
        self.device_info: dict = {}
        self.latency_s = None

    def start(self) -> None:
        import sounddevice as sd

        def cb(indata, frames, _time_info, status):
            now = time.perf_counter()
            if self.t_audio0 is None:
                self.t_audio0 = now - frames / SAMPLE_RATE
            if status:
                self.warnings.append(str(status))
            try:
                self.q.put_nowait(np.frombuffer(bytes(indata), dtype="<i2").astype(np.float32) / 32768.0)
            except queue.Full:
                self.error = "Audio buffer overflow: the system is not sending audio fast enough"

        try:
            info = sd.query_devices(self.device, kind="input")
            self.device_info = {"name": info.get("name"), "index": info.get("index"),
                                "default_samplerate": info.get("default_samplerate")}
            self.stream = sd.RawInputStream(samplerate=SAMPLE_RATE, blocksize=self.blocksize, device=self.device,
                                            channels=1, dtype="int16", callback=cb)
            self.stream.start()
            self.latency_s = float(self.stream.latency)
        except Exception as e:
            raise SourceError(f"Could not open the microphone: {type(e).__name__}: {e}") from e

    def read(self, timeout: float = 0.2):
        if self.error:
            raise SourceError(self.error)
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return None

    def stop(self) -> None:
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:  # noqa: BLE001, S110
                pass
            self.stream = None
        self.finished = True

    def describe(self) -> dict:
        return {"kind": "mic", "device": self.device_info, "samplerate": SAMPLE_RATE, "chunk_ms": CHUNK_MS,
                "stream_latency_s": self.latency_s}


def read_wav_16k(path: Path) -> np.ndarray:
    import soundfile as sf

    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SAMPLE_RATE:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(int(sr), SAMPLE_RATE)
        x = resample_poly(x, SAMPLE_RATE // g, int(sr) // g).astype(np.float32)
    return np.ascontiguousarray(x, dtype=np.float32)


class WavSource:
    """Replay WAV secepat waktu nyata (jadwal absolut), lalu hening nol maksimal tail_silence_s.

    Sama seperti streaming_client.replay_wave: chunk k pada t0 + k*100 ms; hening ekor supaya endpointing terpicu.
    Pemakai memanggil stop() lebih awal bila semua giliran sudah final (lihat engine).
    """

    kind = "wav"

    def __init__(self, path: Path, tail_silence_s: float):
        self.path = Path(path)
        self.wave = read_wav_16k(self.path)
        self.tail_silence_s = tail_silence_s
        self.q: queue.Queue = queue.Queue()
        self.t_audio0: float | None = None
        self.error = ""
        self.warnings: list[str] = []
        self.finished = False
        self.wav_done = False
        self.n_wav = max(1, -(-len(self.wave) // CHUNK_N))
        self._stop = threading.Event()
        self._th = None

    @property
    def duration_s(self) -> float:
        return len(self.wave) / SAMPLE_RATE

    def start(self) -> None:
        self._th = threading.Thread(target=self._run, daemon=True, name="wav-source")
        self._th.start()

    def _run(self) -> None:
        n_tail = round(self.tail_silence_s * 1000 / CHUNK_MS)
        zeros = np.zeros(CHUNK_N, dtype=np.float32)
        t0 = time.perf_counter()
        dt = CHUNK_MS / 1000.0
        for k in range(self.n_wav + n_tail):
            if self._stop.is_set():
                break
            target = t0 + k * dt
            while True:
                d = target - time.perf_counter()
                if d <= 0:
                    break
                time.sleep(min(d, 0.005) if d < 0.02 else d - 0.01)
            if k == 0:
                self.t_audio0 = time.perf_counter()
            if k < self.n_wav:
                self.q.put(self.wave[k * CHUNK_N:(k + 1) * CHUNK_N])
                if k == self.n_wav - 1:
                    self.wav_done = True
            else:
                self.q.put(zeros)
        self.finished = True

    def read(self, timeout: float = 0.2):
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return None

    def stop(self) -> None:
        self._stop.set()
        if self._th is not None:
            self._th.join(timeout=2)
        self.finished = True

    def describe(self) -> dict:
        return {"kind": "wav", "path": str(self.path), "duration_s": round(self.duration_s, 3),
                "samplerate": SAMPLE_RATE, "chunk_ms": CHUNK_MS, "tail_silence_s": self.tail_silence_s}


class BrowserSource:
    """Audio dari browser: frame biner int16 little-endian mono 16 kHz (biasanya 1600 sampel = 100 ms) yang
    diteruskan backend dari WebSocket. Konversi /32768 sama dengan MicSource (sounddevice int16), sehingga jalur
    setelahnya (TurnSession, endpointing, intent, log) identik dengan mode mic."""

    kind = "browser"

    def __init__(self, client_id: str, queue_max: int = 300, info: dict | None = None):
        self.client_id = client_id
        self.q: queue.Queue = queue.Queue(maxsize=queue_max)
        self.t_audio0: float | None = None
        self.t_last_audio: float | None = None
        self.t_created = time.perf_counter()
        self.error = ""
        self.warnings: list[str] = []
        self.finished = False
        self.n_frames = 0
        self.n_samples = 0
        self.info = dict(info or {})

    def start(self) -> None:
        pass

    def push(self, data: bytes) -> None:
        if self.finished:
            return
        if len(data) % 2:
            self.warnings.append(f"frame ganjil {len(data)} byte dibuang")
            return
        x = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
        now = time.perf_counter()
        if self.t_audio0 is None:
            self.t_audio0 = now - len(x) / SAMPLE_RATE
        self.t_last_audio = now
        self.n_frames += 1
        self.n_samples += len(x)
        try:
            self.q.put_nowait(x)
        except queue.Full:
            self.error = "Audio buffer overflow: the server is not processing browser audio fast enough"

    def idle_s(self) -> float:
        """Detik sejak frame audio terakhir (atau sejak sumber dibuat bila belum ada frame)."""
        return time.perf_counter() - (self.t_last_audio or self.t_created)

    def read(self, timeout: float = 0.2):
        if self.error:
            raise SourceError(self.error)
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return None

    def stop(self) -> None:
        self.finished = True

    def describe(self) -> dict:
        return {"kind": "browser", "client_id": self.client_id, "samplerate": SAMPLE_RATE, "format": "int16le",
                "n_frames": self.n_frames, "stream_s": round(self.n_samples / SAMPLE_RATE, 3),
                "browser_audio": self.info}
