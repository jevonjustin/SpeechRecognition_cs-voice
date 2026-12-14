"""Filter teks ASR: buang halusinasi sebelum ditampilkan / ke intent: pengulangan ("no no no long long long") dan teks
yang jauh lebih panjang dari ucapannya (loop Whisper saat final_timeout: ucapan 2,7 detik jadi +-150 kata)."""
from __future__ import annotations

import re
from itertools import pairwise

# kata angka boleh berulang (nomor pesanan diucapkan per digit: "one one one two")
_NUMBER_WORDS = {"zero", "oh", "o", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
                 "double", "triple"}
_WORD = re.compile(r"[a-z']+|\d+")
# Orang bicara +-2-3 kata/detik; batas ini longgar (kalimat cepat + VAD memotong hening tetap lolos)
MAX_WORDS_PER_S = 5.0
MAX_WORDS_SLACK = 6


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


def too_long(text: str, speech_s: float | None) -> bool:
    """True bila jumlah kata mustahil untuk durasi ucapan (speech_s = akhir - awal ucapan menurut VAD klien)."""
    if speech_s is None or speech_s <= 0:
        return False
    return len(_WORD.findall((text or "").lower())) > MAX_WORDS_PER_S * speech_s + MAX_WORDS_SLACK


def clean_asr_text(text: str, speech_s: float | None = None) -> str:
    """Kembalikan "" bila halusinasi (aplikasi lalu menjawab 'maaf, saya tidak menangkap'), selain itu teks asli.
    speech_s (opsional, hanya teks final): durasi ucapan untuk cek panjang teks."""
    return "" if is_hallucination(text) or too_long(text, speech_s) else text
