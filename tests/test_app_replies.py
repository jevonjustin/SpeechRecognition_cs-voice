"""Uji unit balasan template Tahap B (app/replies.py + app/replies.json). Tanpa model: classify dipalsukan."""
from __future__ import annotations

import copy
import json

import pytest

from app.replies import (
    FALLBACKS,
    INTENT_MAX_WORDS,
    REPLIES_JSON,
    SMALLTALK,
    ReplyBook,
    ReplyConfigError,
    build_reply,
    extract_number,
    is_meaningless,
    load_labels,
)

LABELS = load_labels()
RAW = json.loads(REPLIES_JSON.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def book() -> ReplyBook:
    return ReplyBook.load()


def fake(intent: str, conf: float):
    calls = []

    def classify(tn):
        calls.append(tn)
        return {"intent": intent, "confidence": conf, "inference_ms": 1.0,
                "top3": [{"intent": intent, "confidence": conf}]}

    classify.calls = calls
    return classify


def test_labels_are_the_27_model_intents():
    assert len(LABELS) == 27
    assert len(set(LABELS)) == 27


@pytest.mark.parametrize("intent", LABELS)
def test_every_intent_replies_without_number(book, intent):
    r = build_reply("please help me with this request", fake(intent, 0.99), book, threshold=0.5)
    assert r["fallback"] is None
    assert r["intent"] == intent
    assert r["template_id"] == f"intents.{intent}.reply"
    assert r["reply"] and "{" not in r["reply"]
    assert r["number"] is None and r["number_echoed"] is False


@pytest.mark.parametrize("intent", LABELS)
def test_every_intent_replies_with_number(book, intent):
    r = build_reply("my order is 4 8 2 1 3 please", fake(intent, 0.99), book, threshold=0.5)
    assert r["fallback"] is None and r["reply"] and "{" not in r["reply"]
    assert r["number"] == "48213"
    if intent in book.number_intents:
        assert r["number_echoed"] is True
        assert r["template_id"] == f"intents.{intent}.reply_with_number"
        assert "48213" in r["reply"]
    else:
        assert r["number_echoed"] is False
        assert r["template_id"] == f"intents.{intent}.reply"
        assert "48213" not in r["reply"]


def test_echo_number_off_uses_plain_reply(book):
    r = build_reply("cancel order 48213", fake("cancel_order", 0.99), book, threshold=0.5, echo_number=False)
    assert r["number_echoed"] is False and r["number"] is None
    assert r["template_id"] == "intents.cancel_order.reply"


def test_number_intents_are_order_invoice_refund(book):
    assert set(book.number_intents) == {"cancel_order", "change_order", "check_invoice", "delivery_period",
                                        "get_invoice", "get_refund", "track_order", "track_refund"}


@pytest.mark.parametrize("conf", [0.0, 0.3, 0.49, 0.4999])
def test_below_threshold_gives_low_confidence(book, conf):
    r = build_reply("i want to track my order", fake("track_order", conf), book, threshold=0.5)
    assert r["fallback"] == "low_confidence"
    assert r["template_id"] == "fallbacks.low_confidence"
    assert r["reply"] == RAW["fallbacks"]["low_confidence"]["reply"]
    assert r["intent"] == "track_order" and r["confidence"] == conf  # tetap dicatat untuk log
    assert r["number_echoed"] is False


@pytest.mark.parametrize("thr,conf", [(0.5, 0.5), (0.7, 0.7), (0.5, 0.51), (0.3, 0.99)])
def test_at_or_above_threshold_is_answered(book, thr, conf):
    r = build_reply("i want to track my order", fake("track_order", conf), book, threshold=thr)
    assert r["fallback"] is None and r["template_id"] == "intents.track_order.reply"


@pytest.mark.parametrize("text", ["", "   ", "...", "?!", "um", "Uh.", "hmm", "you", "ok", "12345", None])
def test_empty_or_meaningless_gives_empty_input_without_classifying(book, text):
    clf = fake("track_order", 0.99)
    r = build_reply(text, clf, book, threshold=0.5)
    assert r["fallback"] == "empty_input"
    assert r["template_id"] == "fallbacks.empty_input"
    assert "didn't catch that" in r["reply"]
    assert r["classified"] is False and r["inference_ms"] is None
    assert clf.calls == []


@pytest.mark.parametrize("text", ["refund", "cancel order", "track my order", "hello i want to cancel my order",
                                  "hi cancel order", "thanks i want a refund", "what's the weather today"])
def test_meaningful_text_is_classified(book, text):
    clf = fake("get_refund", 0.99)
    r = build_reply(text, clf, book, threshold=0.5)
    assert r["classified"] is True and len(clf.calls) == 1


def test_model_failure_gives_error_reply(book):
    def boom(_tn):
        raise RuntimeError("model gagal")

    r = build_reply("i want to track my order", boom, book, threshold=0.5)
    assert r["fallback"] == "error" and r["template_id"] == "fallbacks.error"
    assert r["reply"] == RAW["fallbacks"]["error"]["reply"]
    assert "model gagal" in r["error"]


def test_text_norm_is_model_input(book):
    clf = fake("track_order", 0.99)
    build_reply("  I'd like to TRACK my order!! ", clf, book, threshold=0.5)
    assert clf.calls == ["id like to track my order"]


@pytest.mark.parametrize("text,want", [
    ("cancel purchase 48213, I need help", "48213"),
    ("order 4 8 2 1 3", "48213"),
    ("invoice 1, 2, 5, 8, 8", "12588"),
    ("ticket 48-213", "48213"),
    ("for egg 2, 1, 3. I need help", None),   # 3 digit < 4
    ("order 12 then 345678", "345678"),        # deretan terpanjang
    ("track order four eight two one three", None),  # angka sebagai kata tidak dikenali
    ("", None),
])
def test_extract_number(text, want):
    assert extract_number(text) == want


def test_is_meaningless():
    assert is_meaningless("") and is_meaningless("um") and is_meaningless("ok") and is_meaningless("2024")
    assert not is_meaningless("refund") and not is_meaningless("hello") and not is_meaningless("uh huh yes")


# ------------------------------------------------------------------ validasi replies.json
def test_shipped_file_is_valid(book):
    assert set(book.intents) == set(LABELS)
    assert set(book.fallbacks) == set(FALLBACKS)


def _bad(mutate) -> str:
    data = copy.deepcopy(RAW)
    mutate(data)
    with pytest.raises(ReplyConfigError) as ei:
        ReplyBook(data, LABELS)
    return str(ei.value)


def test_missing_intent_is_rejected():
    msg = _bad(lambda d: d["intents"].pop("track_refund"))
    assert "track_refund" in msg and "tanpa template" in msg


def test_unknown_intent_is_rejected():
    msg = _bad(lambda d: d["intents"].__setitem__("track_parcel", {"reply": "Sure."}))
    assert "track_parcel" in msg


def test_missing_fallback_is_rejected():
    assert "low_confidence" in _bad(lambda d: d["fallbacks"].pop("low_confidence"))


def test_bad_placeholders_are_rejected():
    assert "placeholder" in _bad(lambda d: d["intents"]["track_order"].__setitem__(
        "reply_with_number", "Tracking order {order_id}."))
    assert "placeholder" in _bad(lambda d: d["intents"]["track_order"].__setitem__("reply", "Order {number}."))
    assert "placeholder" in _bad(lambda d: d["intents"]["track_order"].__setitem__(
        "reply_with_number", "Tracking your order now."))
    assert "rusak" in _bad(lambda d: d["intents"]["track_order"].__setitem__("reply", "Order {number."))
    assert "placeholder" in _bad(lambda d: d["fallbacks"]["error"].__setitem__("reply", "Error {number}."))


def test_digits_in_template_are_rejected():
    assert "angka" in _bad(lambda d: d["intents"]["get_refund"].__setitem__(
        "reply", "Refunds take 14 days."))


def test_empty_reply_is_rejected():
    assert "tidak kosong" in _bad(lambda d: d["intents"]["review"].__setitem__("reply", "  "))


# ------------------------------------------------------------------ isi template (gaya FAQ, tanpa percakapan lanjutan)
def _intent_templates():
    for name, entry in RAW["intents"].items():
        for k, tpl in entry.items():
            yield f"{name}.{k}", tpl


BANNED = ("please tell", "please share", "please confirm", "please provide", "let me know", "tell me",
          "i'll", "i will", "we'll", "we will", "connect you", "send it", "record your")


@pytest.mark.parametrize("where,tpl", list(_intent_templates()))
def test_intent_templates_are_faq_answers(where, tpl):
    low = tpl.lower()
    assert "?" not in tpl, where
    assert not any(b in low for b in BANNED), (where, [b for b in BANNED if b in low])
    assert len(tpl.split()) <= INTENT_MAX_WORDS, where
    rest = tpl.split("\n")[1:]
    if rest:  # pembuka + langkah "- ..." (daftar bernomor di UI) + paling banyak satu catatan biasa di akhir
        steps = [x for x in rest if x.startswith("- ")]
        assert 2 <= len(steps) <= 6 and rest[:len(steps)] == steps and len(rest) - len(steps) <= 1, where
    else:
        assert 1 <= tpl.count(".") <= 3, where  # 1-3 kalimat


@pytest.mark.parametrize("intent", sorted(k for k, v in RAW["intents"].items() if "reply_with_number" in v))
def test_number_version_confirms_number_first(intent):
    tpl = RAW["intents"][intent]["reply_with_number"]
    assert "{number}" in tpl.split("\n")[0], tpl  # nomor disebut di kalimat pertama


def test_low_confidence_asks_to_rephrase_with_two_examples():
    tpl = RAW["fallbacks"]["low_confidence"]["reply"]
    assert tpl.count('"') == 4 and "another way" in tpl


# ------------------------------------------------------------------ smalltalk (aturan sebelum classifier)
def _smalltalk_replies(kind):
    """Balasan utama + variasi (Kiko memilih acak salah satunya)."""
    e = RAW["smalltalk"][kind]
    return [e["reply"], *e.get("variants", [])]


@pytest.mark.parametrize("kind,phrase", [(k, ph) for k in SMALLTALK for ph in RAW["smalltalk"][k]["phrases"]])
def test_every_smalltalk_phrase_matches_without_classifier(book, kind, phrase):
    clf = fake("track_order", 0.99)
    r = build_reply(phrase, clf, book, threshold=0.8)
    assert clf.calls == []
    assert r["smalltalk"] == kind and r["intent"] == f"smalltalk_{kind}"
    assert r["template_id"] == f"smalltalk.{kind}" and r["reply"] in _smalltalk_replies(kind)
    assert r["classified"] is False and r["confidence"] is None and r["fallback"] is None


@pytest.mark.parametrize("text,kind", [("Hello!", "greeting"), ("Hi.", "greeting"), ("Good morning.", "greeting"),
                                       ("Thank you.", "thanks"), ("Thanks!", "thanks"), ("Bye.", "goodbye"),
                                       ("That's all.", "goodbye"), ("Okay, thank you.", "thanks")])
def test_smalltalk_after_text_norm(book, text, kind):
    assert build_reply(text, fake("track_order", 0.99), book, threshold=0.8)["smalltalk"] == kind


def test_greeting_mentions_what_kiko_can_help_with():
    low = RAW["smalltalk"]["greeting"]["reply"].lower()
    assert all(w in low for w in ("order", "refund", "invoice", "account"))


def test_smalltalk_single_phrase_up_to_four_words(book):
    assert book.match_smalltalk("thats all thank you") == "goodbye"


@pytest.mark.parametrize("text,kind", [
    ("thank you bye", "goodbye"), ("ok thanks bye", "goodbye"), ("Okay, thanks. Bye!", "goodbye"),
    ("hi good morning", "greeting"), ("hello hi", "greeting"), ("hello thank you", "thanks"),
    ("thanks a lot thank you", "thanks"), ("thank you so much goodbye", "goodbye"),
    ("hello there good morning", "greeting"), ("bye bye see you later", "goodbye"),
    ("good morning thank you", "thanks"), ("thank you thats all", "goodbye"),
    ("no thank you", "thanks"), ("no no thanks", "thanks"),
])
def test_smalltalk_combinations(book, text, kind):
    clf = fake("track_order", 0.99)
    r = build_reply(text, clf, book, threshold=0.8)
    assert clf.calls == [] and r["smalltalk"] == kind and r["intent"] == f"smalltalk_{kind}"
    assert r["reply"] in _smalltalk_replies(kind)


@pytest.mark.parametrize("text,kind", [
    ("how are you", "how_are_you"), ("Hi, how are you?", "how_are_you"), ("mm hi how are you", "how_are_you"),
    ("Alright, how are you?", "how_are_you"), ("Hey Kiko!", "greeting"), ("how are you bye", "goodbye"),
])
def test_smalltalk_how_are_you_and_lead_fillers(book, text, kind):
    clf = fake("track_order", 0.99)
    r = build_reply(text, clf, book, threshold=0.8)
    assert clf.calls == [] and r["smalltalk"] == kind and r["reply"] in _smalltalk_replies(kind)


def test_smalltalk_word_limit_is_six(book):
    assert book.match_smalltalk("hello hello hello hello hello hello") == "greeting"   # 6 kata
    assert book.match_smalltalk("hello hello hello hello hello hello hello") is None   # 7 kata


@pytest.mark.parametrize("text", [
    "thank you thank you thank you bye",        # 7 kata > 6
    "hello i want to track my order",           # ada bagian bukan frasa
    "thanks i want a refund",
    "hi cancel order",
    "bye now",                                   # "now" bukan frasa
    "good",                                      # bukan frasa utuh
    "thank you very much and bye",               # "and" bukan frasa
])
def test_non_smalltalk_goes_to_classifier(book, text):
    clf = fake("get_refund", 0.99)
    r = build_reply(text, clf, book, threshold=0.8)
    assert r["smalltalk"] is None and r["classified"] is True and len(clf.calls) == 1


# ------------------------------------------------------------------ validator: aturan baru
def test_question_mark_in_intent_template_is_rejected():
    assert "tanda tanya" in _bad(lambda d: d["intents"]["track_order"].__setitem__(
        "reply", "Would you like to track your order in My Orders?"))


def test_too_long_intent_template_is_rejected():
    assert "maksimal" in _bad(lambda d: d["intents"]["review"].__setitem__("reply", " ".join(["word"] * (INTENT_MAX_WORDS + 1)) + "."))


def test_missing_smalltalk_is_rejected():
    assert "smalltalk 'thanks'" in _bad(lambda d: d["smalltalk"].pop("thanks"))
    assert "'smalltalk'" in _bad(lambda d: d.pop("smalltalk"))


def test_bad_smalltalk_phrases_are_rejected():
    assert "lebih dari" in _bad(lambda d: d["smalltalk"]["greeting"]["phrases"].append(
        "hello how are you today"))
    assert "duplikat" in _bad(lambda d: d["smalltalk"]["thanks"]["phrases"].append("bye"))
    assert "tidak kosong" in _bad(lambda d: d["smalltalk"]["goodbye"].__setitem__("phrases", []))
