"""Bahan bersama uji dialog: classify palsu per kalimat, tanggal tetap, dan pembantu giliran."""
from __future__ import annotations

import json
from datetime import date

from app.dialogue import Dialogue, demo_order
from app.replies import REPLIES_JSON, ReplyBook, build_reply

RAW = json.loads(REPLIES_JSON.read_text(encoding="utf-8"))


TODAY = date(2026, 12, 12)  # Sabtu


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


def steps(dlg: Dialogue, book: ReplyBook, *texts: str) -> list[dict]:
    return [turn(dlg, book, t) for t in texts]


def new(dbook, book) -> Dialogue:
    return Dialogue(dbook, book, today=lambda: TODAY)


def num_with_status(status: str) -> str:
    return next(str(n) for n in range(10000, 10100) if demo_order(str(n), TODAY)["status"] == status)
