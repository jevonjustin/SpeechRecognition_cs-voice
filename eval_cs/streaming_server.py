"""Server WhisperLive (faster_whisper, CPU) untuk evaluasi streaming, mengikuti start_server.py repo teman.

Jalankan di eval_cs/.venv-live:
  eval_cs/.venv-live/Scripts/python.exe eval_cs/streaming_server.py --model finetuned --port 9090

Sejak S1 server dijalankan oleh paket asr_server (ROOT/asr_server, subclass WhisperLive + instrumentasi, pesan
mendapat processed_until_s dan decode_ms; --preset whisperlive_default = perilaku WhisperLive tanpa perubahan).
Identik dengan FRIEND/start_server.py (CUDA_VISIBLE_DEVICES='', TranscriptionServer().run('127.0.0.1', port,
backend='faster_whisper', faster_whisper_custom_model_path=<model>, single_model=True, max_clients=1,
max_connection_time=3600)) kecuali model dipilih lewat --model dan port lewat --port.

Yang sebenarnya dipakai server (dibaca dari kode WhisperLive f26bdd5):
  device cpu (CUDA disembunyikan), compute_type int8 (faster_whisper_backend.py:92-97), cpu_threads=0
  (default WhisperModel -> ctranslate2 memilih sendiri), num_workers=1. Tidak ada parameter run() untuk
  mengubahnya; default tidak diubah. Model dimuat malas saat klien pertama terhubung.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asr_server.presets import PRESETS  # murni data, tanpa dependensi

MODEL_DIRS = {"finetuned": common.CT2_FINETUNED, "baseline": common.CT2_BASELINE}
HOST = "127.0.0.1"
# Argumen TranscriptionServer.run yang dipakai (dicatat ke meta oleh eval_streaming.py).
SERVER_RUN_ARGS = {"backend": "faster_whisper", "single_model": True, "max_clients": 1,
                   "max_connection_time": 3600}
# Dari kode (bukan runtime): faster_whisper_backend.py:92-97,178-183 dan WhisperModel.__init__ default.
SERVER_EFFECTIVE = {"device": "cpu", "compute_type": "int8", "cpu_threads": 0, "num_workers": 1,
                    "cuda_visible_devices": ""}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split(chr(10))[0])
    ap.add_argument("--model", choices=sorted(MODEL_DIRS), required=True)
    ap.add_argument("--port", type=int, default=9090)
    ap.add_argument("--preset", choices=list(PRESETS), default="whisperlive_default")
    ap.add_argument("--cpu-threads", type=int, default=None)
    ap.add_argument("--instrument-log", default=None)
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU int8 seperti start_server.py teman
    model = MODEL_DIRS[args.model]
    if not (model / "model.bin").is_file():
        raise SystemExit(f"model.bin tidak ditemukan di {model}")

    # Server sebenarnya ada di asr_server (subclass WhisperLive + instrumentasi); lihat asr_server/__init__.py.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from asr_server import server as asr_server

    argv = ["--model", str(model), "--port", str(args.port), "--preset", args.preset]
    if args.cpu_threads is not None:
        argv += ["--cpu-threads", str(args.cpu_threads)]
    if args.instrument_log:
        argv += ["--instrument-log", args.instrument_log]
    print(f"streaming_server: model={args.model} dir={model} port={args.port} pid={os.getpid()}", flush=True)
    return asr_server.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
