"""asr_server: server streaming ASR kita, dibangun di atas WhisperLive f26bdd5 (faster_whisper, CPU int8).

Paket WhisperLive terpasang di eval_cs/.venv-live TIDAK diedit. Modul ini membungkus/men-subclass kelasnya:

- ServeClientFasterWhisper  -> InstrumentedClient (server.py): hook instrumentasi, preset kwargs transcribe,
  cpu_threads opsional, pemuatan model sekali per proses (preload).
- TranscriptionServer       -> dipakai apa adanya (run() dengan argumen sama seperti FRIEND/start_server.py).

Jalankan (dari root repo, di eval_cs/.venv-live):
  eval_cs/.venv-live/Scripts/python.exe -m asr_server.server --model finetuned --port 9090 \
      --preset whisperlive_default|k3like [--cpu-threads N] [--instrument-log log.jsonl] [--no-single-model] [--lazy-load]

Antarmuka tetap (dipakai klien S2): setiap pesan transkripsi {"uid","segments"} ditambah dua field
  processed_until_s : detik audio stream klien (sejak awal stream) yang tercakup dekode yang menghasilkan pesan
                      (ujung jendela audio yang didekode); semua field asli tidak berubah.
  decode_ms         : waktu dinding (ms) satu panggilan transcribe (VAD + fitur + dekode) untuk pesan itu.
"""
