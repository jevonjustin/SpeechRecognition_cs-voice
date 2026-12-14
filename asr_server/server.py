"""Server streaming ASR (WhisperLive f26bdd5 + hook instrumentasi). Lihat asr_server/__init__.py untuk ringkasan.

Hook yang ditambahkan di atas perilaku WhisperLive (selebihnya tidak diubah):
  1. websocket proxy (_SendProxy): menambah processed_until_s, window_start_s (awal jendela audio yang didekode,
     detik aliran), decode_ms, dan avg_logprob (rata-rata segmen hasil dekode) ke pesan {"uid","segments"}.
  2. get_audio_chunk_for_processing/transcribe_audio/handle_transcription_output: mencatat jendela audio, waktu
     dekode, jumlah segmen, dan menulis log JSONL per langkah dekode.
  3. create_model: salinan backend/faster_whisper_backend.py:138-183 (cabang model lokal saja; tidak pernah
     mengunduh) dengan cpu_threads opsional dan pembungkus preset kwargs transcribe.
  4. preload model sekali saat start (SINGLE_MODEL diisi sebelum klien pertama). --lazy-load = perilaku asli
     (model dimuat saat klien pertama, server.py:1138 "TODO: load model initially").
  5. batas giliran (multi-giliran dalam satu koneksi): klien boleh mengirim frame TEKS
     {"type": "turn_boundary", "at_s": X}. Sebelum dekode berikutnya, timestamp_offset dinaikkan ke X (bila X lebih
     besar) dan status keluaran berulang (prev_out, same_output_count) direset, sehingga jendela dekode tidak lagi
     memuat audio giliran sebelumnya. Tanpa frame ini perilaku identik dengan sebelumnya (frame audio biner dan
     END_OF_AUDIO diproses persis seperti whisper_live server.py get_audio_from_websocket).
     Alasan: dengan vad_filter=True faster-whisper membuang hening antargiliran, jadi audio yang belum di-commit
     (commit WhisperLive baru terjadi setelah >= 2 segmen atau same_output_threshold dekode identik) didekode ulang
     bersama giliran baru sebagai SATU segmen yang melintasi beberapa giliran.
Modul whisper_live diimpor malas supaya --help jalan tanpa .venv-live.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
K2_ART = ROOT / "artifacts" / "asr" / "k2" / "run" / "artifacts"
MODEL_DIRS = {"finetuned": K2_ART / "ct2_model", "baseline": K2_ART / "ct2_baseline"}
HOST = "127.0.0.1"
# int8 (default, sama seperti evaluasi) | int8_float32 | float32. Ganti lewat env var ASR_COMPUTE_TYPE.
COMPUTE_TYPE = os.environ.get("ASR_COMPUTE_TYPE", "int8")
# Sama dengan FRIEND/start_server.py (backend/single_model/max_clients/max_connection_time).
SERVER_RUN_ARGS = {"backend": "faster_whisper", "max_clients": 1, "max_connection_time": 3600}

_LOCK = threading.Lock()
LOGGER = logging.getLogger("asr_server")


class _Log:
    """Penulis JSONL aman-thread."""

    def __init__(self, path: str | None):
        self.path = path
        self.fh = open(path, "w", encoding="utf-8") if path else None  # noqa: SIM115 (dibuka selama proses)

    def write(self, obj: dict) -> None:
        if self.fh is None:
            return
        with _LOCK:
            self.fh.write(json.dumps(obj, ensure_ascii=False) + "\n")
            self.fh.flush()


def _proc():
    try:
        import psutil

        return psutil.Process()
    except ImportError:
        return None


def build(cfg: dict):
    """Impor whisper_live, buat kelas klien terinstrumentasi, kembalikan (InstrumentedClient, effective_kwargs)."""
    import inspect

    import torch
    from whisper_live.backend import faster_whisper_backend as fwb
    from whisper_live.transcriber.transcriber_faster_whisper import WhisperModel

    from asr_server.presets import BACKEND_EXPLICIT, PRESETS

    base_cls = fwb.ServeClientFasterWhisper
    overrides = PRESETS[cfg["preset"]]
    log: _Log = cfg["log"]
    proc = _proc()

    class _PresetTranscriber:
        """Membungkus WhisperModel; override preset menimpa kwargs yang dikirim backend."""

        def __init__(self, model):
            self.model = model

        def transcribe(self, audio, **kw):
            kw.update(overrides)
            return self.model.transcribe(audio, **kw)

        def __getattr__(self, name):
            return getattr(self.model, name)

    class _SendProxy:
        """Pembungkus websocket milik klien: menyuntik field ke pesan segmen."""

        def __init__(self, ws):
            self._ws = ws
            self.inject = None
            self.last_segments = None

        def send(self, msg):
            inj = self.inject
            if inj is not None and isinstance(msg, str) and '"segments"' in msg:
                d = json.loads(msg)
                if "segments" in d:
                    d.update(inj)
                    self.last_segments = d["segments"]
                    msg = json.dumps(d)
            return self._ws.send(msg)

        def __getattr__(self, name):
            return getattr(self._ws, name)

    def load_transcriber(model_ref: str, compute_type: str, device: str):
        """Salinan cabang model lokal backend/faster_whisper_backend.py:143-183; tanpa unduhan."""
        import ctranslate2

        if not (os.path.isdir(model_ref) and ctranslate2.contains_model(model_ref)):
            raise RuntimeError(f"asr_server hanya memuat direktori model CT2 lokal, bukan '{model_ref}' (tidak ada unduhan)")
        LOGGER.info(f"Loading model: {model_ref}")
        kw = {}
        if cfg["cpu_threads"] is not None:
            kw["cpu_threads"] = cfg["cpu_threads"]
        t0 = time.perf_counter()
        m = WhisperModel(model_ref, device=device, compute_type=compute_type, local_files_only=True, **kw)
        LOGGER.info(f"Model loaded in {time.perf_counter() - t0:.2f}s")
        log.write({"type": "model_loaded", "t": time.perf_counter(), "model": model_ref,
                   "load_s": round(time.perf_counter() - t0, 3), "pid": os.getpid()})
        return _PresetTranscriber(m)

    class InstrumentedClient(base_cls):
        SINGLE_MODEL = None  # diisi preload atau klien pertama (kelas ini; modul fwb di-rebind ke kelas ini)

        def __init__(self, websocket, *a, **kw):
            self._proxy = _SendProxy(websocket)
            self._rec = None
            self._buf = (0.0, 0.0)
            self._pending_boundary = None
            super().__init__(self._proxy, *a, **kw)

        def request_turn_boundary(self, at_s: float) -> None:
            """Dipanggil thread penerima; diterapkan oleh thread dekode sebelum dekode berikutnya."""
            with self.lock:
                cur = self._pending_boundary
                self._pending_boundary = at_s if cur is None else max(cur, at_s)

        def _apply_turn_boundary(self) -> None:
            with self.lock:
                at = self._pending_boundary
                if at is None:
                    return
                self._pending_boundary = None
                old = self.timestamp_offset
                buf_end = self.frames_offset + (0 if self.frames_np is None else self.frames_np.shape[0] / self.RATE)
                applied = at > old
                if applied:
                    self.timestamp_offset = min(at, buf_end)
                self.prev_out = ""
                self.current_out = ""
                self.same_output_count = 0
                self.end_time_for_same_output = None
            LOGGER.info(f"turn_boundary at_s={at:.3f} timestamp_offset {old:.3f} -> {self.timestamp_offset:.3f}")
            log.write({"type": "turn_boundary", "t": time.perf_counter(), "uid": self.client_uid, "at_s": at,
                       "old_offset_s": round(old, 3), "new_offset_s": round(self.timestamp_offset, 3),
                       "applied": applied})

        def create_model(self, device):  # salinan fwb:138-183, hanya model lokal
            self.transcriber = load_transcriber(self.model_size_or_path, self.compute_type, device)

        def get_audio_chunk_for_processing(self):  # base.py:239-257 + batas giliran + catat jendela
            self._apply_turn_boundary()
            with self.lock:
                samples_take = max(0, (self.timestamp_offset - self.frames_offset) * self.RATE)
                start = self.frames_offset + int(samples_take) / self.RATE
            input_bytes, duration = super().get_audio_chunk_for_processing()
            self._buf = (start, start + duration)
            return input_bytes, duration

        def _write_rec(self, completed=None, sent=False):
            rec = self._rec
            if rec is None:
                return
            rec["last_segment_completed"] = completed
            rec["sent"] = sent
            rec["same_output_count"] = self.same_output_count
            rec["timestamp_offset_s"] = round(self.timestamp_offset, 3)
            log.write(rec)
            self._rec = None

        def transcribe_audio(self, input_sample):
            bs, be = self._buf
            c0 = proc.cpu_times() if proc else None
            t0 = time.perf_counter()
            err = None
            result = None
            try:
                result = super().transcribe_audio(input_sample)
                return result
            except Exception as e:
                err = repr(e)
                raise
            finally:
                dt = time.perf_counter() - t0
                cpu_s = None
                if proc and c0:
                    c1 = proc.cpu_times()
                    cpu_s = round((c1.user - c0.user) + (c1.system - c0.system), 3)
                self._rec = {
                    "type": "decode", "uid": self.client_uid, "t": t0 + dt, "buffer_start_s": round(bs, 3),
                    "buffer_end_s": round(be, 3), "audio_len_s": round(be - bs, 3), "decode_ms": round(dt * 1000, 1),
                    "n_segments": None if result is None else len(result), "proc_threads": proc.num_threads() if proc else None,
                    "proc_cpu_s": cpu_s,
                }
                if result:
                    temps = [getattr(x, "temperature", None) for x in result]
                    temps = [x for x in temps if x is not None]
                    self._rec["max_temperature"] = max(temps) if temps else None
                if err:
                    self._rec["error"] = err
                self._proxy.inject = {"processed_until_s": round(be, 3), "window_start_s": round(bs, 3),
                                      "decode_ms": round(dt * 1000, 1)}
                lps = [x.avg_logprob for x in result or [] if getattr(x, "avg_logprob", None) is not None]
                if lps:  # keyakinan dekode jendela ini (rata-rata segmen); klien lama mengabaikan field ini
                    self._proxy.inject["avg_logprob"] = round(sum(lps) / len(lps), 3)
                if err or result is None or self.language is None:
                    self._write_rec()

        def handle_transcription_output(self, result, duration):
            self._proxy.last_segments = None
            try:
                super().handle_transcription_output(result, duration)
            finally:
                segs = self._proxy.last_segments
                self._write_rec(completed=(segs[-1].get("completed") if segs else None), sent=bool(segs))
                self._proxy.inject = None

    # Rebind: server.py mengimpor ServeClientFasterWhisper dari modul ini saat initialize_client dipanggil,
    # dan backend memakai nama global yang sama untuk SINGLE_MODEL.
    fwb.ServeClientFasterWhisper = InstrumentedClient

    def effective_kwargs() -> dict:
        sig = inspect.signature(WhisperModel.transcribe)
        eff = {n: p.default for n, p in sig.parameters.items()
               if p.default is not inspect.Parameter.empty}
        for k, (v, _src) in BACKEND_EXPLICIT.items():
            eff[k] = v
        eff.update(overrides)
        return {k: (v if isinstance(v, (int, float, str, bool, list, dict, type(None))) else str(v)) for k, v in eff.items()}

    def preload(model_ref: str):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device != "cpu":
            raise RuntimeError("CUDA terdeteksi; server ini harus CPU (CUDA_VISIBLE_DEVICES='')")
        InstrumentedClient.SINGLE_MODEL = load_transcriber(model_ref, COMPUTE_TYPE, device)

    return InstrumentedClient, effective_kwargs(), preload


def make_server_class():
    """TranscriptionServer + frame kontrol teks turn_boundary (lihat docstring modul, butir 5)."""
    import numpy as np
    from whisper_live.server import TranscriptionServer

    class BoundaryTranscriptionServer(TranscriptionServer):
        def get_audio_from_websocket(self, websocket):
            frame_data = websocket.recv()
            while isinstance(frame_data, str) and self._control(websocket, frame_data):
                frame_data = websocket.recv()
            # Selebihnya salinan whisper_live/server.py get_audio_from_websocket (f26bdd5), tanpa perubahan.
            if frame_data == b"END_OF_AUDIO":
                return False
            audio_format = self.audio_formats.get(websocket)
            if audio_format == "uint8":
                audio_np = np.frombuffer(frame_data, dtype=np.uint8)
                return (audio_np.astype(np.float32) - 128.0) / 128.0
            if self.raw_pcm_input or audio_format == "int16":
                audio_np = np.frombuffer(frame_data, dtype=np.int16)
                return audio_np.astype(np.float32) / 32768.0
            return np.frombuffer(frame_data, dtype=np.float32)

        def _control(self, websocket, text: str) -> bool:
            try:
                msg = json.loads(text)
            except ValueError:
                return False
            if not isinstance(msg, dict) or msg.get("type") != "turn_boundary":
                return False
            client = self.client_manager.get_client(websocket)
            if client and hasattr(client, "request_turn_boundary"):
                client.request_turn_boundary(float(msg["at_s"]))
            return True

    return BoundaryTranscriptionServer


def main(argv=None) -> int:
    # presets.py murni data: aman untuk --help tanpa whisper_live
    from asr_server.presets import PRESETS

    ap = argparse.ArgumentParser(description="Server streaming ASR (WhisperLive f26bdd5 + instrumentasi)")
    ap.add_argument("--model", required=True, help="finetuned | baseline | path direktori model CT2")
    ap.add_argument("--port", type=int, default=9090)
    ap.add_argument("--preset", choices=list(PRESETS), default="whisperlive_default")
    ap.add_argument("--cpu-threads", type=int, default=None,
                    help="intra-op threads ctranslate2 (default: tidak diatur = WhisperLive, cpu_threads=0)")
    ap.add_argument("--instrument-log", default=None, help="path JSONL log per langkah dekode")
    ap.add_argument("--single-model", action=argparse.BooleanOptionalAction, default=True,
                    help="satu model bersama (default on, seperti start_server.py teman)")
    ap.add_argument("--lazy-load", action="store_true",
                    help="muat model saat klien pertama (perilaku asli WhisperLive) alih-alih saat start")
    args = ap.parse_args(argv)

    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU int8 seperti start_server.py teman
    model = MODEL_DIRS.get(args.model, Path(args.model))
    if not (Path(model) / "model.bin").is_file():
        raise SystemExit(f"model.bin tidak ditemukan di {model}")
    model = str(model)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = _Log(args.instrument_log)
    cfg = {"preset": args.preset, "cpu_threads": args.cpu_threads, "log": log}

    t_start = time.perf_counter()
    _client_cls, eff, preload = build(cfg)
    server_cls = make_server_class()

    header = {"type": "header", "t": time.perf_counter(), "pid": os.getpid(), "model": model, "model_arg": args.model,
              "port": args.port, "preset": args.preset, "cpu_threads": args.cpu_threads,
              "cpu_threads_effective_note": "None -> WhisperModel default 0 (ctranslate2 memilih)",
              "single_model": args.single_model, "lazy_load": args.lazy_load, "compute_type": COMPUTE_TYPE,
              "effective_transcribe_kwargs": eff, "run_args": {**SERVER_RUN_ARGS, "single_model": args.single_model}}
    print("asr_server effective transcribe kwargs:\n" + json.dumps(eff, indent=1, default=str), flush=True)
    log.write(header)
    print(f"asr_server: model={args.model} dir={model} port={args.port} preset={args.preset} compute_type={COMPUTE_TYPE} "
          f"cpu_threads={args.cpu_threads} single_model={args.single_model} pid={os.getpid()}", flush=True)

    if args.single_model and not args.lazy_load:
        preload(model)
    print(f"asr_server: startup_s={time.perf_counter() - t_start:.2f} (impor + preload)", flush=True)
    log.write({"type": "startup", "t": time.perf_counter(), "startup_s": round(time.perf_counter() - t_start, 3)})

    server_cls().run(HOST, port=args.port, faster_whisper_custom_model_path=model,
                              single_model=args.single_model, **SERVER_RUN_ARGS)
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    raise SystemExit(main())
