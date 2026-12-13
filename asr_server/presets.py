"""Preset kwargs WhisperModel.transcribe untuk asr_server. Murni data (tanpa dependensi).

whisperlive_default : tidak ada override (persis perilaku WhisperLive f26bdd5).
k3like              : meniru sebagian setelan K3 offline: beam_size 3, temperature 0 (satu nilai, tanpa fallback),
                      condition_on_previous_text False. Yang lain (VAD, ambang, prompt, without_timestamps, dst) tidak diubah.
guard_ngram         : k3like + no_repeat_ngram_size 4. Pengaman terhadap loop repetisi ("z. z. z." pada cs31, I=115).
                      Satu opsi pengaman; TIDAK ada filter teks. Tetap tanpa fallback temperature (latensi k3like).
guard_fallback      : beam_size 3 + fallback temperature DIBATASI (0.0, 0.2), best_of 1, compression_ratio_threshold 2.4,
                      log_prob_threshold -1.0, condition_on_previous_text False. Pengaman terhadap stall fallback
                      default (6 suhu x best_of 5 -> dekode 2-13 s -> final_timeout).
Alasan nilai + bukti parameter dipakai ctranslate2 generate: lihat laporan proyek.
Parameter yang sengaja TIDAK dipakai: hallucination_silence_threshold (hanya berlaku bila word_timestamps=True,
transcriber_faster_whisper.py:1225-1241; backend mengirim word_timestamps=False), repetition_penalty (menghukum semua
token yang sudah muncul, merusak angka/kata berulang yang sah).
"""
from __future__ import annotations

# --- Kiko (aplikasi live) -------------------------------------------------------------------------
# Kosakata toko online untuk Whisper. Pendek saja: prompt panjang malah bisa "dibacakan" saat hening.
CS_PROMPT = ("Customer service for an online store: order, order number, track, tracking, delivery, shipping, "
             "invoice, refund, cancel, payment, account, password, complaint, human agent.")
CS_HOTWORDS = "order track invoice refund cancel shipping delivery payment account password complaint agent"
# VAD server lebih ketat (default WhisperLive hanya {"threshold": 0.5})
KIKO_VAD = {"threshold": 0.6, "min_speech_duration_ms": 250, "min_silence_duration_ms": 500, "speech_pad_ms": 200}

PRESETS: dict[str, dict] = {
    "whisperlive_default": {},
    "k3like": {"beam_size": 3, "temperature": 0.0, "condition_on_previous_text": False},
    "guard_ngram": {"beam_size": 3, "temperature": 0.0, "condition_on_previous_text": False,
                    "no_repeat_ngram_size": 4},
    "guard_fallback": {"beam_size": 3, "temperature": [0.0, 0.2], "best_of": 1,
                       "compression_ratio_threshold": 2.4, "log_prob_threshold": -1.0,
                       "condition_on_previous_text": False},
    # Kiko live app: guard_ngram + kosakata domain + VAD/ambang lebih ketat. TIDAK dipakai evaluasi WER.
    # no_repeat_ngram_size 6 = batas atas digit sama berturut-turut. 4 memotong "two" x5 jadi x4; 8 membiarkan Whisper
    # melantur ("two" x5 terdengar x8). Nomor yang salah dengar ditangani baca ulang + kotak ketik di app/dialogue.py,
    # loop halusinasi lain oleh app/textfilter.py.
    "kiko_app": {"beam_size": 3, "temperature": 0.0, "condition_on_previous_text": False,
                 "no_repeat_ngram_size": 6,
                 "initial_prompt": CS_PROMPT,
                 "vad_parameters": KIKO_VAD,
                 "no_speech_threshold": 0.5, "log_prob_threshold": -1.0},
    # Varian untuk dibandingkan: hotwords alih-alih initial_prompt
    "kiko_hotwords": {"beam_size": 3, "temperature": 0.0, "condition_on_previous_text": False,
                      "no_repeat_ngram_size": 6,
                      "hotwords": CS_HOTWORDS,
                      "vad_parameters": KIKO_VAD,
                      "no_speech_threshold": 0.5, "log_prob_threshold": -1.0},
}

# Argumen yang diteruskan backend ke transcribe() (backend/faster_whisper_backend.py:254-262) dan asalnya.
# nilai default bila klien tidak mengirim opsi terkait.
BACKEND_EXPLICIT = {
    "initial_prompt": (None, "opsi klien initial_prompt (server.py:375)"),
    "language": ("en", "opsi klien language (server.py:371); model custom tidak berakhiran 'en' (backend:86)"),
    "task": ("transcribe", "opsi klien task (server.py:372)"),
    "vad_filter": (True, "opsi klien use_vad (server.py:537,377)"),
    "vad_parameters": ({"threshold": 0.5}, "opsi klien vad_parameters atau default backend:89"),
    "hotwords": (None, "opsi klien hotwords (server.py:385)"),
    "word_timestamps": (False, "opsi klien word_timestamps (server.py:387)"),
}
