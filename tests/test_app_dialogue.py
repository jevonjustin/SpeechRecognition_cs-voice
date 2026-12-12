"""Uji unit percakapan lanjutan demo (app/dialogue.py + bagian dialogue di app/replies.json). Tanpa model: classify
dipalsukan per kalimat."""
from __future__ import annotations

import copy
import json
from datetime import date

import pytest

from app.dialogue import ORDER_STEPS, Dialogue, DialogueBook, demo_order, find_number, only_number, spoken_number
from app.replies import REPLIES_JSON, ReplyBook, ReplyConfigError, build_reply

RAW = json.loads(REPLIES_JSON.read_text(encoding="utf-8"))
TODAY = date(2026, 12, 12)  # Sabtu


@pytest.fixture(scope="module")
def book() -> ReplyBook:
    return ReplyBook.load()


@pytest.fixture(scope="module")
def dbook(book) -> DialogueBook:
    return DialogueBook.load(REPLIES_JSON, book)


def clf(table: dict[str, tuple[str, float]]):
    """classify palsu: text_norm -> (intent, confidence); kalimat lain -> complaint 0.30 (di bawah ambang)."""
    def classify(tn):
        intent, conf = table.get(tn, ("complaint", 0.30))
        return {"intent": intent, "confidence": conf, "inference_ms": 1.0, "top3": [{"intent": intent,
                                                                                     "confidence": conf}]}
    return classify


TABLE = {
    "where is my order": ("track_order", 0.97),
    "i need a copy of my invoice": ("get_invoice", 0.95),
    "i want to talk to a human agent": ("contact_human_agent", 0.99),
    "i want to track order 58201": ("track_order", 0.98),
    "i want a refund": ("get_refund", 0.96),
    "can you also check where my order five eight two zero one is": ("track_order", 0.93),
    # RoBERTa yang sebenarnya memberi intent lain dengan confidence tinggi untuk deretan angka saja (uji E2E)
    "five eight two zero one": ("change_order", 0.96),
    "my order number is four eight two one three": ("change_order", 0.99),
    "cancel my order 58201": ("cancel_order", 0.97),
}


def turn(dlg: Dialogue, book: ReplyBook, text: str) -> dict:
    return dlg.respond(text, build_reply(text, clf(TABLE), book, threshold=0.8))


def new(dbook, book) -> Dialogue:
    return Dialogue(dbook, book, today=lambda: TODAY)


# ------------------------------------------------------------------ nomor
@pytest.mark.parametrize("text,want", [
    ("five eight two zero one", "58201"),
    ("it's five, eight, two, zero, one.", "58201"),
    ("five eight two oh one", "58201"),
    ("double five three one", "5531"),
    ("five eight 201", "58201"),
    ("I want to track my order for two", None),   # "to/for" bukan angka; satu digit terlalu pendek
    ("oh five eight two", None),                  # "oh" di awal = interjeksi, sisanya hanya 3 digit
    ("one two three", None),
])
def test_spoken_number(text, want):
    assert spoken_number(text) == want


def test_find_number_prefers_digits():
    assert find_number("order 48213 and five eight two zero one") == "48213"
    assert find_number("order five eight two zero one") == "58201"


# ------------------------------------------------------------------ pesanan demo
def test_demo_order_is_deterministic_and_complete():
    a, b = demo_order("58201", TODAY), demo_order("58201", TODAY)
    assert a == b and a["demo"] is True
    assert a["status"] in ORDER_STEPS and a["steps"] == list(ORDER_STEPS) and a["step"] == ORDER_STEPS.index(a["status"])
    d = date.fromisoformat(a["date"])
    assert (d < TODAY) if a["status"] == "delivered" else (d > TODAY)
    assert a["date_text"].split(",")[0] in ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday",
                                            "Sunday")


def test_demo_orders_cover_every_status():
    seen = {demo_order(str(n), TODAY)["status"] for n in range(10000, 10100)}
    assert seen == set(ORDER_STEPS)


# ------------------------------------------------------------------ alur
def test_ask_then_answer_with_spoken_number(dbook, book):
    dlg = new(dbook, book)
    r = turn(dlg, book, "Where is my order?")
    assert r["dialogue"]["step"] == "ask_number" and r["template_id"] == "dialogue.ask_number.reply"
    assert r["intent"] == "track_order" and r["confidence"] == 0.97 and r["classified"] is True
    assert "?" in r["reply"] and dlg.pending == {"intent": "track_order", "tries": 0}

    r = turn(dlg, book, "five eight two zero one")
    assert r["dialogue"]["step"] == "number_answer" and r["dialogue"]["for_intent"] == "track_order"
    assert r["intent"] == "track_order" and r["classified"] is False and r["confidence"] is None
    assert r["fallback"] is None and r["number"] == "58201" and r["order"]["number"] == "58201"
    assert r["reply"].startswith("Order 58201 ") and r["order"]["date_text"] in r["reply"]
    assert r["dialogue"]["base"]["template_id"] == "intents.change_order.reply"  # RoBERTa's own guess, kept for audit
    assert dlg.pending is None


def test_low_confidence_answer_with_number(dbook, book):
    dlg = new(dbook, book)
    turn(dlg, book, "Where is my order?")
    r = turn(dlg, book, "it is five eight two oh one I believe")
    assert r["dialogue"]["step"] == "number_answer" and r["order"]["number"] == "58201"
    assert r["dialogue"]["base"]["fallback"] == "low_confidence"


@pytest.mark.parametrize("answer,want", [
    ("five, eight, two, zero, one.", "58201"),
    ("My order number is four eight two one three", "48213"),
])
def test_number_only_answer_wins_over_confident_other_intent(dbook, book, answer, want):
    dlg = new(dbook, book)
    turn(dlg, book, "Where is my order?")
    r = turn(dlg, book, answer)
    assert r["dialogue"]["step"] == "number_answer" and r["intent"] == "track_order" and r["order"]["number"] == want
    assert r["dialogue"]["base"]["intent"] == "change_order"


def test_other_request_with_number_switches_intent(dbook, book):
    dlg = new(dbook, book)
    turn(dlg, book, "Where is my order?")
    r = turn(dlg, book, "Cancel my order 58201")
    assert r["intent"] == "cancel_order" and r["dialogue"]["step"] == "number_in_request"
    assert r["template_id"] == "intents.cancel_order.reply_with_number" and "order" not in r and dlg.pending is None


@pytest.mark.parametrize("text,want", [
    ("five eight two zero one", True), ("it's 58201 please", True), ("my order number is 4 8 2 1 3", True),
    ("cancel order 58201", False), ("hello", False), ("", False),
])
def test_only_number(text, want):
    assert only_number(text) is want


def test_number_in_first_request_skips_question(dbook, book):
    dlg = new(dbook, book)
    r = turn(dlg, book, "Can you also check where my order five eight two zero one is?")
    assert r["dialogue"]["step"] == "number_in_request" and r["order"]["number"] == "58201"
    assert r["classified"] is True and r["confidence"] == 0.93 and dlg.pending is None


def test_invoice_answer_uses_reply_with_number(dbook, book):
    dlg = new(dbook, book)
    turn(dlg, book, "I need a copy of my invoice")
    r = turn(dlg, book, "it is 4 8 2 1 3")
    assert r["template_id"] == "intents.get_invoice.reply_with_number" and "48213" in r["reply"]
    assert "order" not in r


def test_retry_then_give_up(dbook, book):
    dlg = new(dbook, book)
    turn(dlg, book, "Where is my order?")
    r = turn(dlg, book, "uh I don't remember")
    assert r["dialogue"]["step"] == "ask_number_retry" and r["intent"] == "track_order" and dlg.pending["tries"] == 1
    r = turn(dlg, book, "no idea sorry")
    assert r["dialogue"]["step"] == "number_gave_up" and r["template_id"] == "intents.track_order.reply"
    assert dlg.pending is None


def test_repeated_request_without_number_gets_general_answer(dbook, book):
    # bug laporan pengguna: permintaan yang diulang dibalas "Sorry, I didn't catch an order number"
    dlg = new(dbook, book)
    assert turn(dlg, book, "I need a copy of my invoice")["dialogue"]["step"] == "ask_number"
    r = turn(dlg, book, "I need a copy of my invoice.")
    assert r["dialogue"]["step"] == "number_skipped" and r["template_id"] == "intents.get_invoice.reply"
    assert r["intent"] == "get_invoice" and r["classified"] is True and r["confidence"] == 0.95
    assert dlg.pending is None


def test_new_request_cancels_question(dbook, book):
    dlg = new(dbook, book)
    turn(dlg, book, "Where is my order?")
    r = turn(dlg, book, "I want a refund")
    assert r["intent"] == "get_refund" and r["dialogue"] is None and dlg.pending is None


def test_goodbye_ends_session_and_clears_question(dbook, book):
    dlg = new(dbook, book)
    turn(dlg, book, "Where is my order?")
    r = turn(dlg, book, "That's all, thank you")
    assert r["smalltalk"] == "goodbye" and r["end_session"] is True and dlg.pending is None
    assert turn(new(dbook, book), book, "thank you").get("end_session") is None  # terima kasih saja: lanjut


def test_human_agent_is_simulated(dbook, book):
    r = turn(new(dbook, book), book, "I want to talk to a human agent")
    assert r["handoff"] == {"demo": True} and r["template_id"] == "dialogue.human_agent.reply"
    assert "demo" in r["reply"].lower()


def test_without_dialogue_section_feature_is_off(book, tmp_path):
    data = copy.deepcopy(RAW)
    del data["dialogue"]
    p = tmp_path / "replies.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    assert DialogueBook.load(p, book) is None


# ------------------------------------------------------------------ validasi
def broken(mutate) -> dict:
    d = copy.deepcopy(RAW["dialogue"])
    mutate(d)
    return d


@pytest.mark.parametrize("mutate,needle", [
    (lambda d: d["ask_number"]["intents"].append("not_an_intent"), "tidak dikenal"),
    (lambda d: d["ask_number"]["intents"].append("complaint"), "reply_with_number"),
    (lambda d: d["ask_number"].update(reply="Say it like 58201."), "angka"),
    (lambda d: d["order_status"]["replies"].update(shipped="Order {number} has shipped."), "placeholder"),
    (lambda d: d["order_status"]["replies"].pop("packed"), "kunci"),
    (lambda d: d["ask_number"].update(max_retries=9), "max_retries"),
    (lambda d: d.update(extra={}), "tidak dikenal"),
])
def test_invalid_dialogue_section_is_rejected(book, mutate, needle):
    with pytest.raises(ReplyConfigError, match=needle):
        DialogueBook(broken(mutate), book)
