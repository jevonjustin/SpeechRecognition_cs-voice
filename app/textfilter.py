"""Filter teks ASR: buang halusinasi berulang ("no no no long long long") sebelum ditampilkan / ke intent."""
from __future__ import annotations

import re
from itertools import pairwise

# kata angka boleh berulang (nomor pesanan diucapkan per digit: "one one one two")
_NUMBER_WORDS = {"zero", "oh", "o", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
                 "double", "triple"}
_WORD = re.compile(r"[a-z']+|\d+")


def is_hallucination(text: str, max_run: int = 3, min_words: int = 6, min_unique_ratio: float = 0.35) -> bool:
    """True bila teks kemungkinan besar halusinasi pengulangan."""
    words = [w for w in _WORD.findall((text or "").lower()) if w not in _NUMBER_WORDS and not w.isdigit()]
    if not words:
        return False
    # 1) kata yang sama lebih dari max_run kali berturut-turut: "no no no no"
    run = 1
    for prev, cur in pairwise(words):
        run = run + 1 if cur == prev else 1
        if run > max_run:
            return True
    # 2) kalimat panjang tapi kosakatanya sangat sedikit: "no no no long long long"
    if len(words) >= min_words and len(set(words)) / len(words) < min_unique_ratio:
        return True
    # 3) frasa 2-3 kata yang diulang 3x berturut-turut: "thank you thank you thank you"
    for n in (2, 3):
        for i in range(len(words) - 3 * n + 1):
            chunk = words[i:i + n]
            if words[i + n:i + 2 * n] == chunk and words[i + 2 * n:i + 3 * n] == chunk:
                return True
    return False


def clean_asr_text(text: str) -> str:
    """Kembalikan "" bila halusinasi (aplikasi lalu menjawab 'maaf, saya tidak menangkap'), selain itu teks asli."""
    return "" if is_hallucination(text) else text
