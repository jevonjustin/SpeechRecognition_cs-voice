"""Normalisasi teks ASR (inverse text normalization, ITN): bentuk ucapan -> bentuk tulisan, satu kali per giliran.

Dijalankan engine pada teks final (setelah app/textfilter.py), SEBELUM intent dan dialog, jadi semua langkah melihat
teks yang sama:
  - deretan angka yang diucapkan per digit -> digit: "five eight two oh one" -> "58201", "double five 3 1" -> "5531",
    "4 8 2 1 3" / "12,588" -> satu nomor. Homofon (to/too/for/ate/won) hanya dihitung bila diapit angka, dan "one"
    setelah kata ganti ("this one", "the other one") bukan angka.
  - kata yang dipecah ASR: "e mail" / "e-mail" -> "email".
Deretan lebih pendek dari NUMBER_MIN_DIGITS (mis. "one item") dan lebih panjang dari NUMBER_MAX_DIGITS (loop
halusinasi Whisper, bukan nomor pesanan) dibiarkan apa adanya.

Evaluasi WER dan intent offline tidak memakai modul ini (mereka punya normalisasi sendiri, eval_cs/common.py).
"""
from __future__ import annotations

import re

NUMBER_MIN_DIGITS = 4
NUMBER_MAX_DIGITS = 8  # nomor pesanan demo 4..8 digit; lebih panjang = salah dengar / halusinasi, minta ulang

DIGIT_WORDS = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
                "seven": "7", "eight": "8", "nine": "9"}
ZERO_LETTERS = ("oh", "o")  # "five eight two oh one": nol hanya bila di tengah deretan digit
REPEAT_WORDS = {"double": 2, "triple": 3}
# "this one", "the other one": kata ganti, bukan angka satu (hanya di awal deretan)
_ONE_PRONOUN_BEFORE = frozenset({"this", "that", "which", "the", "another", "other", "no", "any", "each", "first",
                                 "second", "last", "new", "right", "wrong", "same", "different"})
# homofon angka yang sering ditulis Whisper ("five eight to one five one"). HANYA dihitung bila diapit angka
# (sudah ada digit sebelumnya DAN token berikutnya angka), jadi "I want to track" tetap bukan angka.
HOMOPHONES = {"to": "2", "too": "2", "for": "4", "ate": "8", "won": "1"}
_TOKEN = re.compile(r"[a-z]+|\d+")
_SPLIT_WORDS = (re.compile(r"\be[\s-]+mail(s?)\b", re.IGNORECASE), r"email\1")


def _word(t: str) -> str:
    """Bentuk jamak angka dari ASR ("fives", "sixes") jadi tunggal."""
    if t.endswith("es") and t[:-2] in DIGIT_WORDS:
        return t[:-2]
    if t.endswith("s") and t[:-1] in DIGIT_WORDS:
        return t[:-1]
    return t


def tokens(text: str) -> list[str]:
    """Token kata/digit huruf kecil (jamak angka dinormalkan)."""
    return [_word(t) for t in _TOKEN.findall((text or "").lower())]


def digit_runs(text: str) -> list[tuple[int, int, str]]:
    """Semua deretan angka dalam teks: (awal karakter, akhir karakter, digit). Kata angka, digit, double/triple,
    "oh" di tengah, dan homofon yang diapit angka digabung; kata lain memutus deretan."""
    toks = [(_word(m.group(0)), m.start(), m.end()) for m in _TOKEN.finditer((text or "").lower())]
    runs: list[tuple[int, int, str]] = []
    run, start, end, rep, rep_start = "", None, None, 1, None

    def close():
        nonlocal run, start, end
        if run:
            runs.append((start, end, run))
        run, start, end = "", None, None

    for i, (tok, s, e) in enumerate(toks):
        nxt = toks[i + 1][0] if i + 1 < len(toks) else ""
        if tok in HOMOPHONES and run and (nxt.isdigit() or nxt in DIGIT_WORDS):
            run, end, rep = run + HOMOPHONES[tok], e, 1
            continue
        if tok in REPEAT_WORDS:
            rep, rep_start = REPEAT_WORDS[tok], s
            continue
        if tok.isdigit():
            d = tok
        elif tok == "one" and not run and i and toks[i - 1][0] in _ONE_PRONOUN_BEFORE:
            d = None
        elif tok in DIGIT_WORDS:
            d = DIGIT_WORDS[tok]
        elif tok in ZERO_LETTERS and run:
            d = "0"
        else:
            d = None
        if d is None:
            close()
            rep, rep_start = 1, None
            continue
        if not run:
            start = rep_start if rep > 1 and rep_start is not None else s
        run += d * rep if len(d) == 1 else d
        end, rep, rep_start = e, 1, None
    close()
    return runs


def is_number_length(digits: str, min_digits: int = NUMBER_MIN_DIGITS) -> bool:
    return min_digits <= len(digits) <= NUMBER_MAX_DIGITS


def spoken_number(text: str, min_digits: int = NUMBER_MIN_DIGITS) -> str | None:
    """Deretan digit terpanjang dengan panjang nomor pesanan (min_digits..NUMBER_MAX_DIGITS) dari kata angka
    dan/atau digit: "five eight two zero one" -> "58201". None bila tidak ada."""
    best = None
    for _s, _e, digits in digit_runs(text):
        if is_number_length(digits, min_digits) and (best is None or len(digits) > len(best)):
            best = digits
    return best


def too_long_number(text: str) -> bool:
    """True bila ada deretan angka yang lebih panjang dari nomor pesanan (ASR melantur atau dua nomor tergabung)."""
    return any(len(d) > NUMBER_MAX_DIGITS for _s, _e, d in digit_runs(text))


def normalize(text: str) -> str:
    """Teks final ASR -> bentuk tulisan (lihat docstring modul). Teks tanpa angka/kata pecah tidak berubah."""
    text = _SPLIT_WORDS[0].sub(_SPLIT_WORDS[1], text or "")
    out, last = [], 0
    for s, e, digits in digit_runs(text):
        if is_number_length(digits):
            out += [text[last:s], digits]
            last = e
    return "".join(out) + text[last:]
