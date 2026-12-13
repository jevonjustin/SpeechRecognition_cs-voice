"""Uji pemeriksaan bagian dialogue di app/replies.json (app/dialogue/book.py)."""
from __future__ import annotations

import copy
import json

import pytest
from dialogue_helpers import RAW

from app.dialogue import DialogueBook
from app.replies import ReplyConfigError


# ------------------------------------------------------------------ bagian dialogue tidak ada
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


# ------------------------------------------------------------------ kata kunci cadangan
def test_keyword_intent_longest_phrase_wins(dbook):
    assert dbook.keyword_intent("what is the cancellation fee") == "check_cancellation_fee"
    assert dbook.keyword_intent("i want to cancel") == "cancel_order"
    assert dbook.keyword_intent("hello there") is None
