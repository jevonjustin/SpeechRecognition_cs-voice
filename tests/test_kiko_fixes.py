"""Uji perbaikan dari daftar masalah Kiko: normalisasi teks (ITN), batas nomor, filter teks kepanjangan, smalltalk
salah dengar, aturan percakapan (start over / repeat / help, kesal, di luar layanan, kembali ke alur, batas pengingat
ketik), timeout ASR, ASR ragu, tombol Yes/No, dan endpoint adaptif."""
from __future__ import annotations

import pytest
from dialogue_helpers import PHONE, TABLE, clf, new, num_with_status, turn

from app.itn import normalize, spoken_number, too_long_number
from app.replies import build_reply, extract_number
from app.textfilter import clean_asr_text
from streaming_client.vad import WINDOW, Endpointer


# ------------------------------------------------------------------ C8 normalisasi teks + C1 batas nomor
@pytest.mark.parametrize("text,want", [
    ("my order is five eight two zero one", "my order is 58201"),
    ("order double five three one please", "order 5531 please"),
    ("five eight to one five one", "582151"),
    ("invoice 1, 2, 5, 8, 8", "invoice 12588"),
    ("how about i change my e mail address", "how about i change my email address"),
    ("change my E-mail", "change my email"),
    ("I want to track my order", "I want to track my order"),          # "to" bukan angka
    ("not this one, nine eight seven six five", "not this one, 98765"),  # "this one" bukan angka
    ("one item please", "one item please"),                            # satu digit: bukan nomor
    ("two " * 12, "two " * 12),                                        # 12 digit: loop ASR, dibiarkan
])
def test_itn_normalize(text, want):
    assert normalize(text) == want


def test_number_length_is_capped():
    loop = "1 " * 160  # "satu balasan berisi nomor 160 digit"
    assert extract_number(f"order {loop}") is None and spoken_number("two " * 12) is None
    assert too_long_number("two " * 12) and not too_long_number("five eight two zero one")
    assert extract_number("order 12345678") == "12345678" and extract_number("order 123456789") is None


def test_long_number_is_not_echoed(book):
    r = build_reply("track order " + "4 " * 20, clf({"track order " + "4 " * 19 + "4": ("track_order", 0.99)}),
                    book, threshold=0.8)
    assert r["number"] is None and r["number_echoed"] is False


# ------------------------------------------------------------------ A1 teks lebih panjang dari ucapannya
def test_text_too_long_for_speech_is_dropped():
    letters = "abcdefghij"
    loop = " ".join(f"w{letters[i % 10]}{letters[i // 10 % 10]}{letters[i // 100]}" for i in range(150))  # unik
    assert clean_asr_text(loop, speech_s=2.7) == ""
    assert clean_asr_text("I want to track my order please", speech_s=2.0) != ""
    assert clean_asr_text(loop) == loop  # partial (tanpa durasi): hanya cek pengulangan


# ------------------------------------------------------------------ C2 smalltalk salah dengar
@pytest.mark.parametrize("text,kind", [("that's all, tanks", "goodbye"), ("that's all things", "goodbye"),
                                       ("that's all pangs", "goodbye"), ("okay tanks", "thanks"),
                                       ("thanks you", "thanks"), ("hallo", "greeting")])
def test_smalltalk_mishearings(book, text, kind):
    r = build_reply(text, clf({}), book, threshold=0.8)
    assert r["smalltalk"] == kind


def test_smalltalk_fuzzy_does_not_touch_requests(book):
    assert book.match_smalltalk("i want to buy shoes") is None and book.match_smalltalk("track my order") is None


# ------------------------------------------------------------------ aturan percakapan
EXTRA = {**TABLE,
         "can you recommend a laptop": ("delivery_options", 0.905),
         "who won the football match": ("delivery_period", 0.983),
         "what payment methods do you accept": ("check_payment_methods", 0.99),
         "request a refund you bitch": ("get_refund", 0.97),
         "this is useless": ("complaint", 0.30),
         "track order number of 1 2 3 4 5 6 7 8 9 0": ("track_order", 0.99)}


def say(dlg, book, text, **extra):
    base = build_reply(text, clf(EXTRA), book, threshold=0.8)
    return dlg.respond(text, {**base, **extra})


def test_too_long_number_does_not_reuse_current_order(dbook, book):
    dlg = new(dbook, book)
    for t in ("Where is my order?", "five eight two zero one", "yes"):
        turn(dlg, book, t)
    r = say(dlg, book, "track order number of 1, 2, 3, 4, 5, 6, 7, 8, 9, 0.")  # dari screenshot: dulu jadi 58201
    assert r["dialogue"]["step"] == "number_too_long" and "order" not in r and dlg.pending["step"] == "number"


def test_start_over_cancels_pending_step(dbook, book):
    dlg = new(dbook, book)
    turn(dlg, book, "Where is my order?")
    r = say(dlg, book, "um never mind")
    assert r["dialogue"]["step"] == "start_over" and dlg.pending is None and r["intent"] is None


def test_repeat_shows_last_reply_and_keeps_step(dbook, book):
    dlg = new(dbook, book)
    first = turn(dlg, book, "Where is my order?")
    r = say(dlg, book, "can you repeat that please")
    assert r["reply"] == first["reply"] and r["input"] == {"kind": "order_number"}
    assert r["dialogue"]["step"] == "repeat" and dlg.pending["step"] == "number"
    assert say(new(dbook, book), book, "repeat")["template_id"] == "dialogue.conversation.repeat_none"


def test_help_lists_topics_and_returns_to_step(dbook, book):
    dlg = new(dbook, book)
    turn(dlg, book, "Where is my order?")
    r = say(dlg, book, "what can you do")
    assert r["dialogue"]["step"] == "help" and dlg.pending["step"] == "number"
    assert dbook.conversation["resume"] in r["reply"] and r["input"] == {"kind": "order_number"}


def test_help_inside_a_request_is_a_request(dbook):
    assert dbook.meta("help me track my order") is None and dbook.meta("cancel that order") is None
    assert dbook.meta("cancel that") == "start_over" and dbook.meta("sorry can you repeat that") == "repeat"


def test_side_question_is_answered_then_flow_resumes(dbook, book):
    dlg = new(dbook, book)
    ask = turn(dlg, book, "Where is my order?")
    r = say(dlg, book, "What payment methods do you accept?")
    assert r["intent"] == "check_payment_methods" and r["dialogue"]["step"] == "resume"
    assert r["reply"].endswith(ask["reply"]) and dlg.pending["step"] == "number"
    assert turn(dlg, book, "five eight two zero one")["dialogue"]["step"] == "readback"


def test_thanks_mid_flow_resumes(dbook, book):
    dlg = new(dbook, book)
    turn(dlg, book, "Where is my order?")
    r = say(dlg, book, "thank you")
    assert r["dialogue"]["step"] == "resume" and dlg.pending["step"] == "number"


def test_out_of_scope(dbook, book):
    dlg = new(dbook, book)
    for text in ("Can you recommend a laptop?", "Who won the football match?"):
        r = say(dlg, book, text)
        assert r["template_id"] == "dialogue.conversation.out_of_scope" and r["intent"] is None
        assert r["dialogue"]["base"]["intent"] in ("delivery_options", "delivery_period")  # tebakan model, audit
    assert say(dlg, book, "Where is my order?")["dialogue"]["step"] == "ask_number"


def test_frustration_apologises_then_offers_agent(dbook, book):
    dlg = new(dbook, book)
    r = say(dlg, book, "request a refund you bitch")
    assert r["reply"].startswith(dbook.conversation["calm"]) and r["intent"] == "get_refund"
    r = say(dlg, book, "this is useless")  # kesal + tidak dipahami: agen langsung ditawarkan
    assert r["dialogue"]["step"] == "calm_offer_agent" and dlg.pending["step"] == "agent_offer"
    assert r["input"]["kind"] == "choice"
    assert say(dlg, book, "yes")["handoff"] == {"demo": True}


def test_type_reminders_are_limited(dbook, book):
    dlg = new(dbook, book)
    for t in ("cancel my order 58201", "yes"):  # aksi: kode HP diminta
        turn(dlg, book, t)
    for _ in range(2):
        assert say(dlg, book, "one two three four")["dialogue"]["step"] == "verify_use_keypad"
    r = say(dlg, book, "one two three four")
    assert r["dialogue"]["step"] == "type_limit" and dlg.pending["step"] == "agent_offer"


# ------------------------------------------------------------------ C9 timeout ASR, A6 ASR ragu
def test_asr_timeout_is_not_a_miss(dbook, book):
    dlg = new(dbook, book)
    turn(dlg, book, "Where is my order?")
    for _ in range(4):
        r = say(dlg, book, "", final_status="final_timeout")
        assert r["template_id"] == "dialogue.fallback.asr_timeout" and r["input"] == {"kind": "order_number"}
    assert dlg.misses == 0 and dlg.pending["step"] == "number"


def test_unclear_asr_asks_again_instead_of_guessing(dbook, book):
    dlg = new(dbook, book)
    r = say(dlg, book, "i want a refund for an order 98765", asr_avg_logprob=-1.3)  # model 0.51 + ASR ragu
    assert r["template_id"] == "dialogue.fallback.unclear" and dlg.pending is None
    r = say(new(dbook, book), book, "i want a refund for an order 98765", asr_avg_logprob=-0.3)
    assert r["dialogue"]["step"] == "clarify"  # ASR yakin: tebakan tetap ditanyakan seperti biasa


# ------------------------------------------------------------------ C6 tombol Yes/No
def test_yes_no_buttons_on_readback_and_confirm(dbook, book):
    dlg = new(dbook, book)
    r = turn(dlg, book, f"cancel my order {num_with_status('ordered')}")
    assert [b["value"] for b in r["buttons"]] == ["yes", "no"] and r["input"] == {"kind": "order_number"}
    r = dlg.respond_typed("yes")
    assert r["text_final"] == "Yes" and r["dialogue"]["step"] == "verify"
    r = dlg.respond_typed(PHONE)
    assert r["dialogue"]["step"] == "confirm_action" and r["buttons"][1]["value"] == "no"
    assert dlg.respond_typed("no")["dialogue"]["step"] == "action_kept"


# ------------------------------------------------------------------ A5 endpoint adaptif
class SeqVad:
    def __init__(self, pattern):
        self.pattern, self.i = pattern, 0

    def is_speech(self, _w):
        self.i += 1
        return self.pattern(self.i)


def _end_after(hold_fn, hold_s):
    import numpy as np

    speech_windows = 20  # +-0.64 s ucapan, lalu hening
    ep = Endpointer(SeqVad(lambda i: i <= speech_windows), endpoint_silence_s=0.8, min_speech_s=0.1,
                    hold_s=hold_s, hold_fn=hold_fn)
    for n in range(200):
        for ev in ep.push(np.zeros(WINDOW, dtype=np.float32)):
            if ev.kind == "end":
                return n + 1 - speech_windows
    return None


def test_endpoint_waits_longer_when_sentence_is_hanging():
    plain, hanging = _end_after(None, 0.7), _end_after(lambda: True, 0.7)
    assert plain is not None and hanging is not None and hanging > plain
    assert _end_after(lambda: False, 0.7) == plain
