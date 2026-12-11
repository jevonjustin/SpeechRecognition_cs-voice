"""Aplikasi customer service suara: transkripsi real-time (Tahap A) + intent RoBERTa dan balasan template (Tahap B).

Backend (FastAPI) berjalan di eval_cs/.venv-eval; server ASR (asr_server, WhisperLive) sebagai proses anak di
eval_cs/.venv-live. Tidak mengimpor whisper_live. Lihat README.md.
"""
APP_VERSION = "0.2.0-tahapB"
