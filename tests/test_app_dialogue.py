"""Uji unit percakapan lanjutan demo (app/dialogue.py + bagian dialogue di app/replies.json). Tanpa model: classify
dipalsukan per kalimat."""
from __future__ import annotations

import copy
import json
from datetime import date

import pytest

from app.dialogue import (
    DEMO_ADDRESSES,
    ORDER_STEPS,
    Dialogue,
    DialogueBook,
    demo_order,
    find_number,
    only_number,
    spell_digits,
    spoken_address,
    spoken_number,
    yes_no,
)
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
        intent, conf = table.get(tn, ("complaint", 0.20))  # di bawah clarify.min_confidence
        return {"intent": intent, "confidence": conf, "inference_ms": 1.0, "top3": [{"intent": intent,
                                                                                     "confidence": conf}]}
    return classify


TABLE = {
    "where is my order": ("track_order", 0.97),
    "where is my order one zero zero": ("track_order", 0.97),
    "i want to check another order": ("track_order", 0.95),
    "my payment failed": ("payment_issue", 0.97),
    "i want a refund for an order 98765": ("get_refund", 0.51),  # di bawah ambang: Kiko bertanya dulu
    "i want to complain my item was broken": ("payment_issue", 0.33),  # uji E2E: tebakan model salah
    "how about i change my email address": ("change_shipping_address", 1.0),  # uji E2E: kata "address"
    "can i check another order": ("change_order", 0.99),  # uji E2E: "check" -> change_order
    "how about i change my e mail address": ("change_shipping_address", 1.0),  # uji E2E: ASR "e mail"
    "i need a copy of my invoice": ("get_invoice", 0.95),
    "i want to talk to a human agent": ("contact_human_agent", 0.99),
    "i want to track order 58201": ("track_order", 0.98),
    "i want a refund": ("get_refund", 0.96),
    "can you also check where my order five eight two zero one is": ("track_order", 0.93),
    # RoBERTa yang sebenarnya memberi intent lain dengan confidence tinggi untuk deretan angka saja (uji E2E)
    "five eight two zero one": ("change_order", 0.96),
    "my order number is four eight two one three": ("change_order", 0.99),
    "cancel my order 58201": ("cancel_order", 0.97),
    "i want to change my order": ("change_order", 0.96),
    "i want to change my shipping address": ("change_shipping_address", 0.95),
}
PHONE = RAW["dialogue"]["verify"]["demo_phone_last4"]


def classify(tn):
    """TABLE, plus "<cancel|change|refund> my order <nomor apa pun>" untuk uji per status pesanan."""
    for prefix, intent in (("cancel my order", "cancel_order"), ("change my order", "change_order"),
                           ("refund my order", "get_refund"), ("change the address of order", "change_shipping_address")):
        if tn.startswith(prefix):
            return clf({tn: (intent, 0.97)})(tn)
    return clf(TABLE)(tn)


def turn(dlg: Dialogue, book: ReplyBook, text: str) -> dict:
    return dlg.respond(text, build_reply(text, classify, book, threshold=0.8))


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


# ------------------------------------------------------------------ alur nomor -> baca ulang -> verifikasi
def _num_with_status(status: str) -> str:
    return next(str(n) for n in range(10000, 10100) if demo_order(str(n), TODAY)["status"] == status)


def steps(dlg: Dialogue, book: ReplyBook, *texts: str) -> list[dict]:
    return [turn(dlg, book, t) for t in texts]


def test_ask_readback_verify_then_status(dbook, book):
    dlg = new(dbook, book)
    r = turn(dlg, book, "Where is my order?")
    assert r["dialogue"]["step"] == "ask_number" and r["template_id"] == "dialogue.ask_number.reply"
    assert r["intent"] == "track_order" and r["confidence"] == 0.97 and r["classified"] is True

    r = turn(dlg, book, "five eight two zero one")
    assert r["dialogue"]["step"] == "readback" and r["dialogue"]["via"] == "number_answer"
    assert "five eight two zero one" in r["reply"] and "order" not in r  # belum ada data sebelum verifikasi
    assert r["intent"] == "track_order" and r["classified"] is False
    assert r["dialogue"]["base"]["template_id"] == "intents.change_order.reply"  # tebakan RoBERTa, untuk audit

    r = turn(dlg, book, "yes")
    assert r["dialogue"]["step"] == "verify" and "order" not in r and r["input"] == {"kind": "phone"}
    r = dlg.respond_typed(PHONE)
    assert r["dialogue"]["step"] == "order_status" and r["order"]["number"] == "58201"
    assert r["typed"] is True and r["text_final"] == "••••"  # digit HP tidak pernah ditampilkan/dicatat
    assert r["reply"].startswith("Order 58201 ") and dlg.pending is None and "58201" in dlg.verified


def test_verified_number_skips_readback_and_verify(dbook, book):
    dlg = new(dbook, book)
    steps(dlg, book, "I want to track order 58201", "yes")
    dlg.respond_typed(PHONE)
    r = turn(dlg, book, "I want to track order 58201")
    assert r["dialogue"]["step"] == "order_status" and r["order"]["number"] == "58201"


def test_readback_no_asks_number_again(dbook, book):
    dlg = new(dbook, book)
    steps(dlg, book, "Where is my order?", "five eight to one five one")
    r = turn(dlg, book, "no")
    assert r["dialogue"]["step"] == "readback_wrong" and dlg.pending["step"] == "number"
    assert r["input"] == {"kind": "order_number"}  # salah dengar: nomor boleh diketik
    r = turn(dlg, book, "five eight two one five one")
    assert r["dialogue"]["step"] == "readback" and "five eight two one five one" in r["reply"]


def test_readback_no_wins_over_same_number(dbook, book):
    dlg = new(dbook, book)
    steps(dlg, book, "Where is my order?", "two two two two two two two two")
    r = turn(dlg, book, "no two two two two two two two two")  # ASR salah lagi: tetap "no", bukan membenarkan
    assert r["dialogue"]["step"] == "readback_wrong" and dlg.pending["step"] == "number"


def test_number_steps_offer_typing_box(dbook, book):
    dlg = new(dbook, book)
    assert turn(dlg, book, "Where is my order?")["input"] == {"kind": "order_number"}
    assert turn(dlg, book, "five eight two zero one")["input"] == {"kind": "order_number"}


def test_readback_correction_with_new_number(dbook, book):
    dlg = new(dbook, book)
    steps(dlg, book, "Where is my order?", "five eight two zero one")
    r = turn(dlg, book, "no it's four eight two one three")
    assert r["dialogue"]["step"] == "readback" and dlg.pending["number"] == "48213"


def test_verify_wrong_three_times_hands_over(dbook, book):
    dlg = new(dbook, book)
    steps(dlg, book, "I want to track order 58201", "yes")
    assert dlg.respond_typed("9999")["dialogue"]["step"] == "verify_retry"
    assert dlg.respond_typed("8888")["dialogue"]["step"] == "verify_retry"
    r = dlg.respond_typed("7777")
    assert r["dialogue"]["step"] == "verify_locked" and r["handoff"] == {"demo": True}
    assert dlg.pending is None and "58201" not in dlg.verified and "order" not in r


def test_low_confidence_answer_with_number(dbook, book):
    dlg = new(dbook, book)
    turn(dlg, book, "Where is my order?")
    r = turn(dlg, book, "it is five eight two oh one I believe")
    assert r["dialogue"]["step"] == "readback" and dlg.pending["number"] == "58201"
    assert r["dialogue"]["base"]["fallback"] == "low_confidence"


@pytest.mark.parametrize("answer,want", [
    ("five, eight, two, zero, one.", "58201"),
    ("My order number is four eight two one three", "48213"),
])
def test_number_only_answer_wins_over_confident_other_intent(dbook, book, answer, want):
    dlg = new(dbook, book)
    turn(dlg, book, "Where is my order?")
    r = turn(dlg, book, answer)
    assert r["dialogue"]["step"] == "readback" and r["intent"] == "track_order" and dlg.pending["number"] == want
    assert r["dialogue"]["base"]["intent"] == "change_order"


def test_other_request_with_number_switches_intent(dbook, book):
    dlg = new(dbook, book)
    turn(dlg, book, "Where is my order?")
    r = turn(dlg, book, "Cancel my order 58201")
    assert r["intent"] == "cancel_order" and r["dialogue"]["step"] == "readback"
    assert r["dialogue"]["via"] == "number_in_request" and dlg.pending["intent"] == "cancel_order"


@pytest.mark.parametrize("text,want", [
    ("five eight two zero one", True), ("it's 58201 please", True), ("my order number is 4 8 2 1 3", True),
    ("cancel order 58201", False), ("hello", False), ("", False),
])
def test_only_number(text, want):
    assert only_number(text) is want


def test_invoice_is_sent_to_typed_email(dbook, book):
    dlg = new(dbook, book)
    steps(dlg, book, "I need a copy of my invoice", "it is 4 8 2 1 3", "yes")
    r = dlg.respond_typed(PHONE)
    assert r["dialogue"]["step"] == "ask_email" and r["input"] == {"kind": "email"} and "48213" in r["reply"]
    assert dlg.respond_typed("not an email")["dialogue"]["step"] == "email_retry"
    r = dlg.respond_typed("rani@example.com")
    assert r["dialogue"]["step"] == "invoice_sent" and "r•••@example.com" in r["reply"] and "rani" not in r["reply"]
    turn(dlg, book, "I need a copy of my invoice")  # pesanan yang sama: email terakhir sudah terisi
    assert dlg.pending["step"] == "email"


def test_retry_then_give_up(dbook, book):
    dlg = new(dbook, book)
    turn(dlg, book, "Where is my order?")
    r = turn(dlg, book, "uh I don't remember")
    assert r["dialogue"]["step"] == "ask_number_retry" and r["intent"] == "track_order" and dlg.pending["tries"] == 1
    r = turn(dlg, book, "no idea sorry")
    assert r["dialogue"]["step"] == "number_gave_up" and r["template_id"] == "intents.track_order.reply"
    assert dlg.pending is None


def test_repeated_request_without_number_asks_number_again(dbook, book):
    dlg = new(dbook, book)
    assert turn(dlg, book, "I need a copy of my invoice")["dialogue"]["step"] == "ask_number"
    r = turn(dlg, book, "I need a copy of my invoice.")  # masih mau dibantu: tanya nomor lagi, bukan template umum
    assert r["dialogue"]["step"] == "ask_number_retry" and r["intent"] == "get_invoice"


def test_new_request_cancels_question(dbook, book):
    dlg = new(dbook, book)
    turn(dlg, book, "Where is my order?")
    r = turn(dlg, book, "I need a copy of my invoice")
    assert r["intent"] == "get_invoice" and dlg.pending == {"step": "number", "intent": "get_invoice", "tries": 0}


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


# ------------------------------------------------------------------ aksi pesanan (order_actions)
ACTION_PREFIX = {"cancel_order": "cancel my order", "change_order": "change my order", "get_refund": "refund my order",
                 "change_shipping_address": "change the address of order"}


ADDRESS = "Jalan Sudirman 12, Jakarta"


def _to_confirm(dbook, book, intent: str, status: str):
    """Sampai langkah konfirmasi (atau penolakan status). Ganti alamat: alamat baru diketik dulu."""
    dlg = new(dbook, book)
    num = _num_with_status(status)
    steps(dlg, book, f"{ACTION_PREFIX[intent]} {num}", "yes")
    r = dlg.respond_typed(PHONE)
    if r["dialogue"]["step"] == "ask_address":
        assert r["input"] == {"kind": "address"}
        r = dlg.respond_typed(ADDRESS)
    return dlg, r, num


@pytest.mark.parametrize("intent", sorted(ACTION_PREFIX))
@pytest.mark.parametrize("status", ORDER_STEPS)
def test_action_checks_status_before_confirming(dbook, book, intent, status):
    dlg, r, _num = _to_confirm(dbook, book, intent, status)
    a = RAW["dialogue"]["order_actions"][intent]
    allowed, offer = status in a["allowed"], a.get("offer", {}).get(status)
    assert r["intent"] == (offer or intent) and r["order"]["status"] == status
    if offer:  # tidak boleh, tapi aksi lain ditawarkan sebagai pertanyaan yes/no
        assert r["dialogue"]["step"] == "offer_action" and "yes or no" in r["reply"]
        assert dlg.pending["step"] == "confirm" and dlg.pending["intent"] == offer
    elif allowed:
        assert r["dialogue"]["step"] == "confirm_action" and "yes or no" in r["reply"]
        assert dlg.pending["step"] == "confirm"
    else:
        assert r["dialogue"]["step"] == "action_not_allowed" and dlg.pending is None
        assert r["template_id"] == f"dialogue.order_actions.{intent}.not_allowed.{status}"


@pytest.mark.parametrize("answer,step", [("Yes", "action_done"), ("yes please do it", "action_done"),
                                         ("No, keep it", "action_kept"), ("yes no wait", "action_kept")])
def test_only_clear_yes_runs_the_action(dbook, book, answer, step):
    dlg, _r, num = _to_confirm(dbook, book, "cancel_order", "ordered")
    r = turn(dlg, book, answer)
    assert r["dialogue"]["step"] == step and dlg.pending is None and r["number"] == num
    assert (r.get("order", {}).get("status") == "cancelled") == (step == "action_done")


def test_unclear_confirmation_asks_once_then_keeps(dbook, book):
    dlg, _r, _n = _to_confirm(dbook, book, "change_shipping_address", "packed")
    assert turn(dlg, book, "hmm what")["dialogue"]["step"] == "confirm_action_retry"
    assert turn(dlg, book, "hmm what")["dialogue"]["step"] == "action_kept"


def test_confirmation_dropped_by_other_request(dbook, book):
    dlg, _r, _n = _to_confirm(dbook, book, "cancel_order", "ordered")
    r = turn(dlg, book, "I need a copy of my invoice")
    assert r["intent"] == "get_invoice" and dlg.pending["intent"] == "get_invoice"


# ------------------------------------------------------------------ gagal paham bertahap
def test_misunderstanding_escalates_to_choices_then_agent(dbook, book):
    dlg = new(dbook, book)
    r1, r2, r3 = steps(dlg, book, "blah blah", "something else", "still nothing")
    assert r1["fallback"] == "low_confidence" and r1["dialogue"] is None
    assert r2["dialogue"]["step"] == "fallback_choices" and "order" in r2["reply"]
    assert r3["dialogue"]["step"] == "fallback_offer_agent" and "handoff" not in r3  # ditawarkan, belum disambungkan
    assert turn(dlg, book, "yes")["handoff"] == {"demo": True}
    assert turn(dlg, book, "blah")["dialogue"] is None  # hitungan mulai dari nol lagi


def test_declined_agent_offer(dbook, book):
    dlg = new(dbook, book)
    steps(dlg, book, "blah blah", "something else", "still nothing")
    r = turn(dlg, book, "no thanks")
    assert r["dialogue"]["step"] == "agent_declined" and "handoff" not in r and dlg.pending is None


def test_understood_turn_resets_misunderstanding_count(dbook, book):
    dlg = new(dbook, book)
    steps(dlg, book, "blah blah", "I want to talk to a human agent")
    assert turn(dlg, book, "blah")["dialogue"] is None


# ------------------------------------------------------------------ helper
@pytest.mark.parametrize("text,want", [("five eight to one five one", "582151"), ("five eight too one", "5821"),
                                       ("one for two three", "1423"), ("I want to track my order", None),
                                       ("five to", None)])
def test_number_homophones_only_between_digits(text, want):
    assert spoken_number(text) == want


@pytest.mark.parametrize("text,want", [("yes", "yes"), ("Yeah, that's right", "yes"), ("no", "no"),
                                       ("that's not right", "no"), ("yes no wait", "no"), ("hmm", None)])
def test_yes_no(text, want):
    assert yes_no(text) == want


def test_spell_digits():
    assert spell_digits("58201") == "five eight two zero one"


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
    (lambda d: d["readback"].update(ask="Is that right?"), "placeholder"),
    (lambda d: d["verify"].update(demo_phone_last4="12"), "demo_phone_last4"),
    (lambda d: d["order_actions"]["cancel_order"]["not_allowed"].pop("shipped"), "not_allowed"),
    (lambda d: d["order_actions"]["cancel_order"].update(allowed=["lost"]), "allowed"),
    (lambda d: d["order_actions"].update(not_an_intent={}), "tidak dikenal"),
    (lambda d: d.pop("fallback"), "fallback"),
    (lambda d: d["order_actions"]["get_refund"].update(offer={"shipped": "cancel_order"}), "offer"),
    (lambda d: d["send_invoice"]["intents"].append("complaint"), "ask_number"),
    (lambda d: d["send_invoice"].update(sent="Sent to {email}."), "placeholder"),
    (lambda d: d["offer_agent"].pop("declined"), "declined"),
    (lambda d: d["clarify"].update(ask="Do you want that?"), "placeholder"),
    (lambda d: d["clarify"]["what"].update(not_an_intent="do it"), "tidak dikenal"),
    (lambda d: d["clarify"].update(min_confidence=2), "min_confidence"),
])
def test_invalid_dialogue_section_is_rejected(book, mutate, needle):
    with pytest.raises(ReplyConfigError, match=needle):
        DialogueBook(broken(mutate), book)


# ------------------------------------------------------------------ ketikan (respond_typed)
def test_spoken_phone_digits_are_not_used(dbook, book):
    dlg = new(dbook, book)
    steps(dlg, book, "I want to track order 58201", "yes")
    r = turn(dlg, book, "one two three four")
    assert r["dialogue"]["step"] == "verify_use_keypad" and r["input"] == {"kind": "phone"}
    assert dlg.pending["tries"] == 0 and "58201" not in dlg.verified


def test_new_address_is_typed_and_confirmed(dbook, book):
    dlg, r, num = _to_confirm(dbook, book, "change_shipping_address", "ordered")
    assert r["dialogue"]["step"] == "confirm_action" and ADDRESS in r["reply"]
    old = r["order"]["address"]
    assert r["order"]["new_address"] == ADDRESS and old in DEMO_ADDRESSES  # kartu: alamat lama + usulan baru
    r = turn(dlg, book, "yes")
    assert r["dialogue"]["step"] == "action_done" and ADDRESS in r["reply"] and num in r["reply"]
    assert r["order"]["address"] == ADDRESS and r["order"]["previous_address"] == old


def test_short_or_spoken_address_is_asked_again(dbook, book):
    dlg = new(dbook, book)
    steps(dlg, book, f"change the address of order {_num_with_status('packed')}", "yes")
    assert dlg.respond_typed(PHONE)["dialogue"]["step"] == "ask_address"
    assert turn(dlg, book, "Jalan Sudirman twelve")["dialogue"]["step"] == "address_use_keypad"
    assert dlg.respond_typed("Jl. 1")["dialogue"]["step"] == "address_retry"


@pytest.mark.parametrize("text,want", [
    ("can you change the address to be new square", "be new square"),
    ("I want to change my address to Binus Square please", "Binus Square"),
    ("change the address to Jalan Sudirman 12 for order 58201.", "Jalan Sudirman 12"),
    ("I need to change the address", None),
    ("send it to me", None),
])
def test_spoken_address(text, want):
    assert spoken_address(text) == want


def _to_heard_confirm(dbook, book, status: str = "ordered"):
    dlg = new(dbook, book)
    num = _num_with_status(status)
    steps(dlg, book, f"change the address of order {num} to be new square", "yes")
    return dlg, dlg.respond_typed(PHONE)


def test_heard_address_confirmed_after_verify(dbook, book):
    dlg, r = _to_heard_confirm(dbook, book)
    assert r["dialogue"]["step"] == "confirm_heard_address" and "be new square" in r["reply"]
    assert r["input"] == {"kind": "address", "value": "be new square"}  # kotak terisi, bisa dikoreksi
    assert r["order"]["new_address"] == "be new square"
    r = turn(dlg, book, "yes")
    assert r["dialogue"]["step"] == "action_done" and r["order"]["address"] == "be new square"


def test_changed_address_is_remembered_in_session(dbook, book):
    dlg, _ = _to_heard_confirm(dbook, book)
    num = dlg.pending["number"]
    turn(dlg, book, "yes")
    r = turn(dlg, book, "where is my order")  # pesanan yang sedang dibahas: tanpa nomor lagi
    assert r["dialogue"]["step"] == "order_status" and r["order"]["address"] == "be new square"
    assert r["order"]["number"] == num


def test_partial_number_is_asked_again(dbook, book):
    dlg = new(dbook, book)
    steps(dlg, book, "Where is my order?")
    r = turn(dlg, book, "where is my order one zero zero")  # nomor terlalu pendek: tanya ulang, bukan jawaban umum
    assert r["dialogue"]["step"] == "ask_number_retry"


def test_heard_address_no_asks_to_type(dbook, book):
    dlg, _ = _to_heard_confirm(dbook, book)
    r = turn(dlg, book, "no not be new square")
    assert r["dialogue"]["step"] == "address_heard_wrong" and r["input"] == {"kind": "address"}
    assert dlg.respond_typed(ADDRESS)["dialogue"]["step"] == "confirm_action"
    assert turn(dlg, book, "yes")["order"]["address"] == ADDRESS


def test_heard_address_corrected_by_typing(dbook, book):
    dlg, _ = _to_heard_confirm(dbook, book)
    r = dlg.respond_typed("Binus Square, Jakarta")
    assert r["dialogue"]["step"] == "confirm_action" and r["order"]["new_address"] == "Binus Square, Jakarta"


def test_heard_address_not_asked_when_order_shipped(dbook, book):
    dlg, r = _to_heard_confirm(dbook, book, "shipped")
    assert r["dialogue"]["step"] == "action_not_allowed" and dlg.heard_address is None


def test_typed_order_number_skips_readback(dbook, book):
    dlg = new(dbook, book)
    steps(dlg, book, "Where is my order?", "five eight two zero one", "no")
    r = dlg.respond_typed("58201")
    assert r["dialogue"]["step"] == "verify" and r["text_final"] == "58201"


def test_repeating_the_same_number_confirms_it(dbook, book):
    dlg = new(dbook, book)
    steps(dlg, book, "Where is my order?", "five five five five five")
    assert turn(dlg, book, "five five five five five")["dialogue"]["step"] == "verify"


def test_typed_input_without_a_waiting_step_is_ignored(dbook, book):
    dlg = new(dbook, book)
    assert dlg.respond_typed("1234") is None
    turn(dlg, book, "Where is my order?")
    assert dlg.respond_typed("12")["dialogue"]["step"] == "ask_number_retry"


# ------------------------------------------------------------------ konteks sesi
def _tracked(dbook, book, status: str = "ordered"):
    dlg = new(dbook, book)
    num = _num_with_status(status)
    steps(dlg, book, "Where is my order?", spell_digits(num), "yes")
    dlg.respond_typed(PHONE)
    return dlg, num


def test_phone_is_verified_once_per_session(dbook, book):
    dlg, _ = _tracked(dbook, book)
    other = _num_with_status("packed")
    assert turn(dlg, book, "i want to check another order")["dialogue"]["step"] == "ask_number"
    steps(dlg, book, spell_digits(other))
    r = turn(dlg, book, "yes")
    assert r["dialogue"]["step"] == "order_status" and r["order"]["number"] == other  # tanpa kode HP lagi


def test_follow_up_uses_the_order_being_discussed(dbook, book):
    dlg, num = _tracked(dbook, book, "packed")
    r = turn(dlg, book, "cancel my order")
    assert r["dialogue"]["step"] == "confirm_action" and r["number"] == num and num in r["reply"]


def test_cancelled_order_stays_cancelled(dbook, book):
    dlg, _ = _tracked(dbook, book)
    steps(dlg, book, "cancel my order", "yes")
    r = turn(dlg, book, "change my order")
    assert r["dialogue"]["step"] == "order_cancelled" and r["template_id"] == "dialogue.cancelled_order.action"
    r = turn(dlg, book, "where is my order")
    assert r["template_id"] == "dialogue.cancelled_order.status" and r["order"]["status"] == "cancelled"


def test_refund_before_shipping_offers_cancel(dbook, book):
    dlg, _ = _tracked(dbook, book)
    r = turn(dlg, book, "refund my order")
    assert r["dialogue"]["step"] == "offer_action" and r["intent"] == "cancel_order"
    r = turn(dlg, book, "yes")
    assert r["dialogue"]["step"] == "action_done" and r["order"]["status"] == "cancelled"


def test_payment_issue_answers_then_offers_agent(dbook, book):
    dlg = new(dbook, book)
    r = turn(dlg, book, "my payment failed")
    assert r["dialogue"]["step"] == "agent_offer" and r["reply"].endswith("customer service agent?")
    assert "handoff" not in r
    assert turn(dlg, book, "yes please")["handoff"] == {"demo": True}


def test_this_one_is_not_a_digit():
    assert spoken_number("not this one, nine eight seven six five") == "98765"
    assert spoken_number("the other one is one two three four five") == "12345"
    assert spoken_number("one two three four") == "1234"


def test_plural_digit_words_from_asr():
    assert spoken_number("invoice for order one two three four fives") == "12345"
    assert spoken_number("one two six sixes") == "1266"


def test_unsure_intent_is_confirmed_first(dbook, book):
    dlg = new(dbook, book)
    r = turn(dlg, book, "I want a refund for an order 98765")
    assert r["dialogue"]["step"] == "clarify" and "request a refund" in r["reply"]
    r = turn(dlg, book, "yes")  # nomor dari kalimat awal tetap dipakai
    assert r["intent"] == "get_refund" and r["dialogue"]["step"] == "readback" and dlg.pending["number"] == "98765"


def test_unsure_intent_no_lists_topics(dbook, book):
    dlg = new(dbook, book)
    steps(dlg, book, "I want a refund for an order 98765")
    assert turn(dlg, book, "no")["dialogue"]["step"] == "fallback_choices"


def test_agent_offer_has_buttons(dbook, book):
    dlg = new(dbook, book)
    r = turn(dlg, book, "my payment failed")
    o = RAW["dialogue"]["offer_agent"]
    assert r["input"] == {"kind": "choice", "options": [{"label": o["yes_label"], "value": "yes"},
                                                        {"label": o["no_label"], "value": "no"}]}
    assert r["reply"].split("\n")[-1] == o["ask"]
    assert dlg.respond_typed("maybe") is None  # bukan value tombol
    r = dlg.respond_typed("yes")
    assert r["handoff"] == {"demo": True} and r["text_final"] == o["yes_label"]


def test_another_order_at_email_step_asks_number(dbook, book):
    dlg = new(dbook, book)
    steps(dlg, book, "I need a copy of my invoice", "it is 4 8 2 1 3", "yes")
    dlg.respond_typed(PHONE)
    assert turn(dlg, book, "for another order")["dialogue"]["step"] == "ask_number"


# ------------------------------------------------------------------ kata kunci cadangan + dua pilihan
def test_keyword_and_model_guess_are_offered_together(dbook, book):
    dlg = new(dbook, book)
    r = turn(dlg, book, "i want to complain my item was broken")
    assert r["dialogue"]["options"] == ["complaint", "payment_issue"] and "make a complaint" in r["reply"]
    assert [b["value"] for b in r["input"]["options"]] == ["complaint", "payment_issue", "none"]
    r = turn(dlg, book, "the first one")
    assert r["intent"] == "complaint" and r["dialogue"]["step"] == "agent_offer"


def test_choice_button_picks_intent(dbook, book):
    dlg = new(dbook, book)
    steps(dlg, book, "i want to complain my item was broken")
    r = dlg.respond_typed("complaint")
    assert r["intent"] == "complaint" and r["text_final"] == "Make a complaint"


def test_confident_but_contradicting_words_are_checked(dbook, book):
    dlg = new(dbook, book)
    r = turn(dlg, book, "how about i change my email address")
    assert r["dialogue"]["step"] == "clarify_conflict"
    assert r["dialogue"]["options"] == ["edit_account", "change_shipping_address"]
    r = turn(dlg, book, "the first one")
    assert r["intent"] == "edit_account" and r["template_id"] == "intents.edit_account.reply"


def test_check_another_order_is_not_change_order(dbook, book):
    dlg = new(dbook, book)
    assert turn(dlg, book, "can i check another order")["dialogue"]["options"] == ["track_order", "change_order"]
    r = turn(dlg, book, "track it")  # kata kunci pilihan
    assert r["intent"] == "track_order" and r["dialogue"]["step"] == "ask_number"


@pytest.mark.parametrize("answer", ["no", "something else"])
def test_choice_none_lists_topics(dbook, book, answer):
    dlg = new(dbook, book)
    steps(dlg, book, "i want to complain my item was broken")
    assert turn(dlg, book, answer)["dialogue"]["step"] == "fallback_choices"


def test_keyword_intent_longest_phrase_wins(dbook):
    assert dbook.keyword_intent("what is the cancellation fee") == "check_cancellation_fee"
    assert dbook.keyword_intent("i want to cancel") == "cancel_order"
    assert dbook.keyword_intent("hello there") is None


def test_close_model_guesses_offer_two(dbook, book):
    dlg = new(dbook, book)
    r = {"fallback": "low_confidence", "text_norm": "something about my stuff",
         "top3": [{"intent": "place_order", "confidence": 0.5}, {"intent": "change_order", "confidence": 0.4}]}
    assert dlg._guesses(r, "something about my stuff") == ["place_order", "change_order"]


def test_conflict_is_checked_in_the_middle_of_a_step(dbook, book):
    dlg = new(dbook, book)
    steps(dlg, book, "Where is my order?")
    r = turn(dlg, book, "how about i change my e mail address")
    assert r["dialogue"]["step"] == "clarify_conflict" and dlg.pending["step"] == "clarify"


def test_choice_answer_matches_word_forms(dbook, book):
    dlg = new(dbook, book)
    steps(dlg, book, "can i check another order")
    assert turn(dlg, book, "tracking over")["intent"] == "track_order"  # ASR: "track an order"


def test_yes_to_two_choices_takes_the_first(dbook, book):
    dlg = new(dbook, book)
    steps(dlg, book, "i want to complain my item was broken")
    assert turn(dlg, book, "yes")["intent"] == "complaint"


def test_other_number_at_confirm_switches_order(dbook, book):
    dlg, num = _tracked(dbook, book)
    steps(dlg, book, "refund my order")  # belum dikirim: Kiko menawarkan cancel untuk pesanan yang sedang dibahas
    other = _num_with_status("delivered")
    r = turn(dlg, book, f"not this one, {spell_digits(other)}")
    assert r["dialogue"]["step"] == "readback" and r["intent"] == "get_refund" and dlg.pending["number"] == other
    assert dlg.current == num  # belum ada yang dibatalkan

