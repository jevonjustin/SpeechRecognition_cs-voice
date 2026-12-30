"""Uji pembacaan ucapan (app/dialogue/parse.py) dan pesanan demo (app/dialogue/demo.py). Tanpa model."""
from __future__ import annotations

from datetime import date

import pytest
from dialogue_helpers import TODAY

from app.dialogue import (
    ORDER_STEPS,
    demo_order,
    find_number,
    only_number,
    spell_digits,
    spoken_address,
    spoken_number,
    yes_no,
)


# ------------------------------------------------------------------ nomor lisan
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


@pytest.mark.parametrize("text,want", [("five eight to one five one", "582151"), ("five eight too one", "5821"),
                                       ("one for two three", "1423"), ("I want to track my order", None),
                                       ("five to", None)])
def test_number_homophones_only_between_digits(text, want):
    assert spoken_number(text) == want


def test_this_one_is_not_a_digit():
    assert spoken_number("not this one, nine eight seven six five") == "98765"
    assert spoken_number("the other one is one two three four five") == "12345"
    assert spoken_number("one two three four") == "1234"


def test_plural_digit_words_from_asr():
    assert spoken_number("invoice for order one two three four fives") == "12345"
    assert spoken_number("one two six sixes") == "1266"


def test_find_number_prefers_digits():
    assert find_number("order 48213 and five eight two zero one") == "48213"
    assert find_number("order five eight two zero one") == "58201"


@pytest.mark.parametrize("text,want", [
    ("five eight two zero one", True), ("it's 58201 please", True), ("my order number is 4 8 2 1 3", True),
    ("cancel order 58201", False), ("hello", False), ("", False),
])
def test_only_number(text, want):
    assert only_number(text) is want


# ------------------------------------------------------------------ ya / tidak, alamat, ejaan
@pytest.mark.parametrize("text,want", [("yes", "yes"), ("Yeah, that's right", "yes"), ("no", "no"),
                                       ("that's not right", "no"), ("yes no wait", "no"), ("hmm", None)])
def test_yes_no(text, want):
    assert yes_no(text) == want


@pytest.mark.parametrize("text,want", [
    ("can you change the address to be new square", "be new square"),
    ("I want to change my address to Binus Square please", "Binus Square"),
    ("change the address to Jalan Sudirman 12 for order 58201.", "Jalan Sudirman 12"),
    ("I need to change the address", None),
    ("send it to me", None),
])
def test_spoken_address(text, want):
    assert spoken_address(text) == want


def test_spell_digits():
    assert spell_digits("58201") == "five eight two zero one"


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
