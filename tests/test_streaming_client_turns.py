"""Uji unit streaming_client.TurnSession: isolasi multi-giliran (turn_boundary + window_start_s) tanpa server.

Websocket palsu dan jam palsu; pesan server disuntik ke _on_message. VAD energi (deterministik).
Kesetaraan dengan versi sebelum perbaikan pada data DEV terekam: tests/equiv_streaming_client.py (.venv-eval).
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from streaming_client import TurnSession

SR = 16000
CHUNK = 1600


class FakeWS:
    def __init__(self):
        self.text_frames: list[dict] = []

    def send_binary(self, _b):
        pass

    def send(self, s):
        self.text_frames.append(json.loads(s))


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


class Harness:
    def __init__(self):
        self.clock = Clock()
        self.partials: list[str] = []
        self.finals: list[tuple[int, str]] = []
        self.s = TurnSession("ws://fake", vad="energy", clock=self.clock,
                             on_partial=lambda txt, _i: self.partials.append(txt),
                             on_final=lambda txt, info: self.finals.append((info["index"], txt)))
        self.s._ws = FakeWS()
        self.k = 0
        self.rng = np.random.default_rng(0)

    def feed(self, seconds: float, speech: bool):
        for _ in range(round(seconds * 10)):
            self.clock.t = self.k * 0.1
            x = (0.2 * self.rng.standard_normal(CHUNK)).astype("<f4") if speech else np.zeros(CHUNK, "<f4")
            self.s.feed(x)
            self.k += 1

    def msg(self, segs, pu, window_start=None):
        m = {"uid": "u", "segments": [{"start": f"{a:.3f}", "end": f"{b:.3f}", "text": txt, "completed": c}
                                      for a, b, txt, c in segs], "processed_until_s": pu}
        if window_start is not None:
            m["window_start_s"] = window_start
        self.s._on_message(self.clock.t, m)

    @property
    def sent(self):
        return self.s._ws.text_frames


def two_turns(h: Harness, capable: bool):
    ws = 0.0 if capable else None
    h.feed(0.5, False)
    h.feed(1.0, True)                  # giliran 0: ~0,5-1,5 s
    h.msg([(0.5, 1.5, "hello", False)], 1.5, ws)
    h.feed(1.0, False)                 # endpoint giliran 0 (T = 0,8 s)
    h.msg([(0.5, 1.5, "hello", False)], 2.4, ws)   # pesan qualifying -> final giliran 0
    assert h.finals == [(0, "hello")]
    h.feed(1.0, True)                  # giliran 1: ~2,5-3,5 s
    return h.s.turns[0].speech_end_s


def test_single_turn_sends_no_control_frame():
    h = Harness()
    h.feed(0.5, False)
    h.feed(1.0, True)
    h.msg([(0.5, 1.5, "track my order", False)], 1.5, 0.0)
    h.feed(1.5, False)
    h.msg([(0.5, 1.5, "track my order", False)], 2.4, 0.0)
    h.feed(4.0, False)
    assert h.finals == [(0, "track my order")]
    assert h.sent == [] and h.s.boundaries_sent == []
    assert h.s.turns[0].window_floor_s is None


def test_second_turn_ignores_merged_window_and_old_segments():
    h = Harness()
    end0 = two_turns(h, capable=True)
    t1 = h.s.turns[1]
    gap = t1.speech_start_s - end0
    want = round(end0 + min(0.3, gap / 2), 3)
    assert t1.window_floor_s == want
    assert h.sent == [{"type": "turn_boundary", "at_s": want}]   # dikirim lewat feed (thread pemanggil)
    assert want < t1.speech_start_s
    n_partial = len(h.partials)
    # pesan dari jendela lama (sebelum batas diterapkan server): satu segmen melintasi dua giliran -> diabaikan
    h.msg([(0.5, 3.4, "hello i want a refund", False)], 3.4, 0.0)
    assert len(h.partials) == n_partial and t1.t_first_partial is None
    # jendela baru (window_start_s = batas) -> partial hanya milik giliran 1
    h.msg([(want + 0.2, 3.4, "i want a refund", False)], 3.4, want)
    assert h.partials[-1] == "i want a refund"
    h.feed(1.0, False)  # endpoint giliran 1
    assert h.finals[-1][0] == 0  # belum final: menunggu pesan qualifying dari jendela baru
    # segmen lama yang sudah di-commit sebelum batas (start < batas) ikut terkirim -> harus dibuang
    h.msg([(0.5, 2.9, "hello i want", True), (want + 0.2, 3.5, "i want a refund", False)], 4.0, want)
    assert h.finals[-1] == (1, "i want a refund")


def test_merged_message_alone_cannot_finalize_second_turn():
    h = Harness()
    two_turns(h, capable=True)
    h.feed(1.0, False)  # endpoint giliran 1
    h.msg([(0.5, 3.5, "hello i want a refund", False)], 4.0, 0.0)   # qualifying menurut waktu, tapi jendela lama
    assert h.finals == [(0, "hello")]
    h.feed(3.5, False)  # timeout final (3 s) tanpa pesan jendela baru -> final_timeout dengan teks kosong
    assert h.finals[-1] == (1, "")
    assert h.s.turns[1].status == "final_timeout"


def test_old_server_without_window_start_keeps_original_behaviour():
    h = Harness()
    two_turns(h, capable=False)
    assert h.sent == [] and h.s.turns[1].window_floor_s is None
    h.feed(1.0, False)
    h.msg([(0.5, 3.5, "hello i want a refund", False)], 4.0)
    assert h.finals[-1] == (1, "hello i want a refund")  # perilaku lama (tanpa dukungan server)


def test_boundary_waits_for_previous_final():
    h = Harness()
    h.feed(0.5, False)
    h.feed(1.0, True)
    h.msg([(0.5, 1.5, "hello", False)], 1.2, 0.0)   # belum mencakup akhir ucapan -> giliran 0 belum final
    h.feed(1.0, False)
    h.feed(1.0, True)                                # giliran 1 mulai sebelum giliran 0 final
    assert len(h.s.turns) == 2 and h.s.turns[0].status == "open"
    assert h.sent == [] and h.s.turns[1].window_floor_s is None
    h.msg([(0.5, 3.0, "hello i want", False)], 3.0, 0.0)   # final giliran 0 dari jendela lama: teks terpotong waktu
    assert h.s.turns[0].status == "ok"
    assert h.s.turns[1].window_floor_s is not None
    h.feed(0.1, True)
    assert [f["type"] for f in h.sent] == ["turn_boundary"]


@pytest.mark.parametrize("gap", [1.0, 2.0, 5.0])
def test_boundary_always_before_next_speech(gap):
    h = Harness()
    h.feed(0.5, False)
    h.feed(1.0, True)
    h.msg([(0.5, 1.5, "hello", False)], 1.5, 0.0)
    h.feed(gap, False)
    h.msg([(0.5, 1.5, "hello", False)], 1.5 + gap, 0.0)
    h.feed(1.0, True)
    assert len(h.s.turns) == 2
    t0, t1 = h.s.turns
    assert t0.speech_end_s < t1.window_floor_s < t1.speech_start_s
