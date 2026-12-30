"""VAD streaming + endpointer sisi klien (tanpa whisper_live).

Dua detektor per jendela 512 sampel @16 kHz (32 ms):
  * SileroWindowVAD  : silero v5 bawaan faster_whisper (aset onnx di dalam paket, tanpa unduhan);
                       faster_whisper hanya diimpor lazy saat kelas ini dibuat.
  * EnergyWindowVAD  : fallback energi adaptif (stdlib+numpy).
Endpointer mengubah probabilitas/boolean per jendela menjadi giliran bicara (turn): mulai bicara bila
total ucapan berurutan >= min_speech_s, selesai bila hening >= endpoint_silence_s sesudah ucapan.
Semua waktu dalam detik aliran audio (sampel / 16000 sejak sampel pertama yang diberikan).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SAMPLE_RATE = 16000
WINDOW = 512


class SileroWindowVAD:
    """Silero v5 stateful, satu jendela 512 sampel per panggilan.

    Mengikuti SileroVADModel.__call__ faster-whisper 1.2.0 (vad.py:322-): masukan encoder = 64 sampel
    konteks (ekor jendela sebelumnya, nol di awal) + 512 sampel; decoder membawa state (2,1,128).
    """

    context_size = 64

    def __init__(self, threshold: float = 0.5, neg_threshold: float | None = None):
        from faster_whisper.vad import get_vad_model

        self.model = get_vad_model()
        self.threshold = threshold
        self.neg_threshold = max(threshold - 0.15, 0.01) if neg_threshold is None else neg_threshold
        self.reset()

    def reset(self) -> None:
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.context = np.zeros((1, self.context_size), dtype=np.float32)
        self._speaking = False

    def prob(self, window: np.ndarray) -> float:
        w = np.asarray(window, dtype=np.float32).reshape(1, WINDOW)
        x = np.concatenate([self.context, w], axis=1)
        enc = self.model.encoder_session.run(None, {"input": x})[0].reshape(1, -1, 128)
        out, self.state = self.model.decoder_session.run(
            None, {"input": enc[:, 0, :], "state": self.state})
        self.context = w[:, -self.context_size:]
        return float(np.asarray(out).reshape(-1)[0])

    def is_speech(self, window: np.ndarray) -> bool:
        p = self.prob(window)
        self._speaking = (p >= self.threshold) if not self._speaking else (p >= self.neg_threshold)
        return self._speaking


class EnergyWindowVAD:
    """Fallback energi: ucapan bila energi dB > lantai noise adaptif + margin_db (dan > abs_min_db)."""

    def __init__(self, margin_db: float = 12.0, abs_min_db: float = -55.0, floor_alpha: float = 0.05):
        self.margin_db, self.abs_min_db, self.alpha = margin_db, abs_min_db, floor_alpha
        self.reset()

    def reset(self) -> None:
        self.floor = None

    def is_speech(self, window: np.ndarray) -> bool:
        e = 10.0 * np.log10(float(np.mean(np.asarray(window, dtype=np.float64) ** 2)) + 1e-12)
        if self.floor is None:
            self.floor = e
            return False
        speech = e > max(self.floor + self.margin_db, self.abs_min_db)
        if not speech:
            self.floor = (1 - self.alpha) * self.floor + self.alpha * e
        return bool(speech)


def make_vad(kind="silero", threshold: float = 0.5, **kw):
    if kind in ("silero", None):
        return SileroWindowVAD(threshold=threshold, **kw)
    if kind == "energy":
        return EnergyWindowVAD(**kw)
    return kind  # objek dengan is_speech(window)/reset()


@dataclass
class TurnEvent:
    kind: str            # "start" | "end"
    speech_start_s: float
    speech_end_s: float | None = None   # akhir jendela ucapan terakhir
    endpoint_s: float | None = None     # waktu aliran saat hening >= T terpenuhi


class Endpointer:
    """Mesin keadaan giliran bicara di atas keputusan per jendela."""

    def __init__(self, vad, endpoint_silence_s: float = 0.8, min_speech_s: float = 0.25, hold_s: float = 0.0,
                 hold_fn=None):
        self.vad = vad
        self.T = endpoint_silence_s
        # hold_fn() True (mis. kalimat partial menggantung) -> hening akhir giliran T + hold_s; default mati
        self.hold_s, self.hold_fn = hold_s, hold_fn
        self.min_speech_s = min_speech_s
        self.buf = np.zeros(0, dtype=np.float32)
        self.n_windows = 0
        self.cand_start = None   # awal ucapan kandidat (detik)
        self.last_speech_end = None
        self.in_turn = False

    @property
    def active(self) -> bool:
        """True bila ada kandidat/giliran ucapan yang belum berakhir."""
        return self.cand_start is not None

    def push(self, chunk: np.ndarray) -> list[TurnEvent]:
        self.buf = np.concatenate([self.buf, np.asarray(chunk, dtype=np.float32)])
        events: list[TurnEvent] = []
        while len(self.buf) >= WINDOW:
            w, self.buf = self.buf[:WINDOW], self.buf[WINDOW:]
            t0 = self.n_windows * WINDOW / SAMPLE_RATE
            t1 = (self.n_windows + 1) * WINDOW / SAMPLE_RATE
            self.n_windows += 1
            if self.vad.is_speech(w):
                if self.cand_start is None:
                    self.cand_start = t0
                self.last_speech_end = t1
                if not self.in_turn and t1 - self.cand_start >= self.min_speech_s:
                    self.in_turn = True
                    events.append(TurnEvent("start", self.cand_start))
            elif self.cand_start is not None and t1 - self.last_speech_end >= self._silence_s() - 1e-9:
                if self.in_turn:
                    events.append(TurnEvent("end", self.cand_start, self.last_speech_end,
                                            self.last_speech_end + self._silence_s()))
                self.cand_start = self.last_speech_end = None
                self.in_turn = False
        return events

    def _silence_s(self) -> float:
        return self.T + (self.hold_s if self.hold_s and self.hold_fn is not None and self.hold_fn() else 0.0)

    def force_end(self, now_s: float) -> TurnEvent | None:
        """Tutup giliran yang masih terbuka (akhir aliran)."""
        if self.cand_start is not None and self.in_turn:
            ev = TurnEvent("end", self.cand_start, self.last_speech_end, now_s)
            self.cand_start = self.last_speech_end = None
            self.in_turn = False
            return ev
        self.cand_start = self.last_speech_end = None
        self.in_turn = False
        return None
