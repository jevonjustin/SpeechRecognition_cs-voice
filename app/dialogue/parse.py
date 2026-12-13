"""Membaca jawaban user: nomor pesanan yang diucapkan, yes/no, alamat dari kalimat, email, dan kata kunci."""
from __future__ import annotations

import re

from ..replies import NUMBER_MIN_DIGITS, extract_number

# angka yang diucapkan per digit. Homofon "to/too/for/ate" sengaja tidak dihitung ("I want to track ..." != 2).
_DIGIT_WORDS = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
                "seven": "7", "eight": "8", "nine": "9"}
_ZERO_LETTERS = ("oh", "o")  # "five eight two oh one": nol hanya bila di tengah deretan digit
_REPEAT_WORDS = {"double": 2, "triple": 3}
# "this one", "the other one": kata ganti, bukan angka satu (hanya di awal deretan)
_ONE_PRONOUN_BEFORE = frozenset({"this", "that", "which", "the", "another", "other", "no", "any", "each", "first",
                                 "second", "last", "new", "right", "wrong", "same", "different"})
# homofon angka yang sering ditulis Whisper ("five eight to one five one"). HANYA dihitung bila diapit angka
# (sudah ada digit sebelumnya DAN token berikutnya angka), jadi "I want to track" tetap bukan angka.
_HOMOPHONES = {"to": "2", "too": "2", "for": "4", "ate": "8"}
# kata pengisi di jawaban nomor ("it's ...", "my order number is ...", "... please"). Jawaban yang hanya berisi
# nomor + kata ini selalu dianggap jawaban: RoBERTa (27 kelas, tanpa kelas "lainnya") sering memberi intent lain
# dengan confidence tinggi untuk deretan angka saja, mis. "five eight two zero one" -> change_order 0.96.
_ANSWER_FILLER = frozenset({"a", "an", "and", "ah", "er", "erm", "hmm", "i", "id", "is", "it", "its", "s", "my",
                            "number", "ok", "okay", "order", "please", "so", "sure", "that", "thats", "the", "think",
                            "uh", "um", "well", "yeah", "yep", "yes"})


def _tokens(text: str) -> list[str]:
    """Token kata/digit huruf kecil; bentuk jamak angka dari ASR ("fives", "sixes") jadi tunggal."""
    toks = re.findall(r"[a-z]+|\d+", (text or "").lower())
    return [t[:-2] if t.endswith("es") and t[:-2] in _DIGIT_WORDS
            else t[:-1] if t.endswith("s") and t[:-1] in _DIGIT_WORDS else t for t in toks]


def spoken_number(text: str, min_digits: int = NUMBER_MIN_DIGITS) -> str | None:
    """Deretan digit terpanjang (>= min_digits) dari kata angka dan/atau digit: "five eight two zero one" ->
    "58201", "double five 3 1" -> "5531". None bila tidak ada."""
    best, run, rep = None, "", 1
    toks = _tokens(text)
    for i, tok in enumerate(toks):
        nxt = toks[i + 1] if i + 1 < len(toks) else ""
        if tok in _HOMOPHONES and run and (nxt.isdigit() or nxt in _DIGIT_WORDS):
            run += _HOMOPHONES[tok]
            rep = 1
            continue
        if tok in _REPEAT_WORDS:
            rep = _REPEAT_WORDS[tok]
            continue
        if tok.isdigit():
            d = tok
        elif tok == "one" and not run and i and toks[i - 1] in _ONE_PRONOUN_BEFORE:
            d = None
        elif tok in _DIGIT_WORDS:
            d = _DIGIT_WORDS[tok]
        elif tok in _ZERO_LETTERS and run:
            d = "0"
        else:
            d = None
        if d is None:
            if len(run) >= min_digits and (best is None or len(run) > len(best)):
                best = run
            run, rep = "", 1
            continue
        run += d * rep if len(d) == 1 else d
        rep = 1
    if len(run) >= min_digits and (best is None or len(run) > len(best)):
        best = run
    return best


def find_number(text: str) -> str | None:
    """Nomor pesanan dalam teks final: digit (extract_number) lebih dulu, lalu angka yang diucapkan per kata."""
    return extract_number(text) or spoken_number(text)


def only_number(text: str) -> bool:
    """True bila teks hanya berisi angka (digit/kata angka) dan kata pengisi jawaban, tanpa kata isi lain."""
    toks = _tokens(text)
    return bool(toks) and all(t.isdigit() or t in _DIGIT_WORDS or t in _ZERO_LETTERS or t in _REPEAT_WORDS
                              or t in _HOMOPHONES or t in _ANSWER_FILLER for t in toks)


# jawaban ya/tidak untuk baca ulang nomor dan konfirmasi aksi
_YES = frozenset({"yes", "yeah", "yep", "yup", "sure", "ok", "okay", "confirm", "correct", "right", "absolutely",
                  "definitely", "please"})
_NO = frozenset({"no", "nope", "nah", "dont", "not", "keep", "stop", "wait", "never", "nevermind"})


def yes_no(text: str) -> str | None:
    """"yes" / "no" / None. Kata tidak menang ("yes no wait" -> no): ragu-ragu tidak boleh menjalankan aksi."""
    toks = set(re.findall(r"[a-z]+", (text or "").lower().replace("'", "")))
    if toks & _NO:
        return "no"
    if toks & _YES:
        return "yes"
    return None


ADDRESS_MIN_CHARS = 10  # alamat (ketikan atau ucapan) yang lebih pendek ditanya ulang / diabaikan
EMAIL_RE = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")
# "another/other/different order": pesanan lain, jadi pesanan terakhir di sesi tidak dipakai otomatis
OTHER_ORDER_RE = re.compile(r"\b(?:another|other|different|second|new)\b", re.IGNORECASE)
# jawaban pertanyaan dua pilihan: "the first one" / "the second one"
FIRST_WORDS, SECOND_WORDS = frozenset({"first", "former"}), frozenset({"second", "latter", "last"})
# alamat yang diucapkan di permintaan: "change the address to X", "ship it to X", "send my order to X"
_ADDRESS_RE = re.compile(r"\b(?:address|ship|send|deliver)\w*\b.*?\bto\s+(.+)$", re.IGNORECASE)
_ADDRESS_TAIL_RE = re.compile(r"\s+(?:for|of|on)\s+(?:my\s+|the\s+)?order\b.*$|[\s.,!?]+(?:please|instead)?[\s.,!?]*$",
                              re.IGNORECASE)


def spoken_address(text: str) -> str | None:
    """Alamat setelah kata alamat/kirim + "to", tanpa ekor "for order ..."/"please". None bila tidak ada atau
    terlalu pendek. ASR sering salah dengar nama tempat, jadi hasilnya selalu dikonfirmasi dan bisa diketik ulang."""
    m = _ADDRESS_RE.search(text or "")
    if not m:
        return None
    addr = _ADDRESS_TAIL_RE.sub("", m.group(1)).strip()
    return addr if len(addr) >= ADDRESS_MIN_CHARS else None


def mask_email(email: str) -> str:
    """"rani@gmail.com" -> "r•••@gmail.com": cukup untuk dikenali, tidak terbaca utuh di layar/log."""
    name, _, domain = email.partition("@")
    return f"{name[:1]}•••@{domain}"


def word_hit(words: list[str], kw: str) -> bool:
    """Kata kunci satu kata cocok juga dengan bentuk turunannya ("track" ~ "tracking", "refund" ~ "refunds");
    kata kunci pendek (< 4 huruf) harus sama persis."""
    return any(w == kw or (len(kw) >= 4 and w.startswith(kw)) for w in words)


def spell_digits(number: str) -> str:
    """"58201" -> "five eight two zero one" (dibacakan ulang per digit, jelas juga untuk TTS)."""
    words = {v: k for k, v in _DIGIT_WORDS.items()}
    return " ".join(words[d] for d in number)
