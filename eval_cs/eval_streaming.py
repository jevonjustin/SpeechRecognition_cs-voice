"""Evaluasi ASR streaming: replay rekaman eval_cs ke server (WhisperLive f26bdd5 / asr_server) lewat websocket,
waktu nyata, memakai klien bersama ROOT/streaming_client (tanpa whisper_live).

Jalankan di eval_cs/.venv-live. Per (model, preset): jalankan streaming_server.py sebagai subprocess, proses semua
file satu per satu (satu koneksi per file), lalu matikan seluruh pohon proses server (try/finally + atexit).

Definisi final (klien, bukan commit native): VAD silero sisi klien menentukan akhir ucapan; setelah hening >=
--endpoint-silence-s, final = teks dari pesan server pertama dengan processed_until_s >= akhir ucapan (atau aturan
cadangan bila server tidak mengirim field itu). Tidak ada pesan dalam --final-wait-s -> status final_timeout.
Komit native WhisperLive (12 dekode identik) tetap dicatat bila teramati dalam --native-wait-s (pembanding).

Latency: t_final_after_speech_end_s = t_final - (t0 + speech_end_true_s); t0 = chunk audio pertama dikirim;
speech_end_true_s = akhir frame aktif terakhir make_noisy.active_mask (parameter default) pada rekaman CLEAN
pembicara/id yang sama (nilai yang sama untuk kondisi snr10/snr5). Sudah termasuk endpoint_silence_s.
t_final_after_end_s = salinan t_final_after_speech_end_s (kompatibel dengan summarize.py); terisi hanya untuk
status ok (final_timeout: kosong; nilai mentah di t_final_raw_after_speech_end_s).
"""
from __future__ import annotations

import argparse
import atexit
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT_DIR))
import common
import make_noisy
import streaming_server as ss

from asr_server.presets import PRESETS as _PRESET_KWARGS
from streaming_client import CLIENT_OPTIONS, replay_wave

HOST = ss.HOST
MODELS = ("finetuned", "baseline")
PRESETS = tuple(_PRESET_KWARGS)  # semua preset di asr_server/presets.py
LEGACY_BOTH = ("whisperlive_default", "k3like")  # arti 'both' (kompatibel)
# Server dijalankan sebagai `python -m asr_server.server` (cwd = ROOT). eval_cs/streaming_server.py membatasi --preset
# ke dua nilai lama dan hanya meneruskan argumen ke asr_server.server.main, jadi dilewati agar preset baru bisa dipakai.
SERVER_MODULE = "asr_server.server"

# cpu_threads server: WhisperModel(...) dibuat tanpa cpu_threads (faster_whisper_backend.py:178-183) ->
# default transcriber_faster_whisper.py:581 = 0 (ctranslate2 memilih sendiri), kecuali --cpu-threads diberikan.
SERVER_CPU_THREADS = "0 (default ctranslate2; tidak diatur server) kecuali --cpu-threads"
# Argumen transcribe() yang dikirim backend (faster_whisper_backend.py:254-262); sisanya default
# WhisperModel.transcribe (transcriber_faster_whisper.py:692-736).
SERVER_TRANSCRIBE_DEFAULTS = {
    "passed_by_backend": {"initial_prompt": None, "language": "en", "task": "transcribe", "vad_filter": True,
                          "vad_parameters": {"threshold": 0.5}, "hotwords": None, "word_timestamps": False},
    "library_defaults": {"beam_size": 5, "best_of": 5, "patience": 1, "length_penalty": 1,
                         "repetition_penalty": 1, "no_repeat_ngram_size": 0,
                         "temperature": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0], "compression_ratio_threshold": 2.4,
                         "log_prob_threshold": -1.0, "no_speech_threshold": 0.6,
                         "condition_on_previous_text": True, "prompt_reset_on_temperature": 0.5,
                         "suppress_blank": True, "suppress_tokens": [-1], "without_timestamps": False,
                         "max_initial_timestamp": 1.0, "max_new_tokens": None, "clip_timestamps": "0",
                         "hallucination_silence_threshold": None},
    "vad_options_effective": {"threshold": 0.5, "neg_threshold": None, "min_speech_duration_ms": 0,
                              "max_speech_duration_s": "inf", "min_silence_duration_ms": 2000,
                              "speech_pad_ms": 400},
}
# Server yang sedang hidup (untuk atexit).
_ACTIVE: list = []


# ------------------------------------------------------------------ server lifecycle
def port_open(port: int, host: str = HOST) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def start_server(model: str, port: int, log_path: Path, wait_s: float = 120.0, preset: str = "whisperlive_default",
                 extra_args: list | None = None):
    import psutil  # noqa: F401  (pastikan tersedia sebelum menyalakan server)

    if port_open(port):
        raise RuntimeError(f"port {port} sudah dipakai; hentikan proses itu dulu")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logf = open(log_path, "a", encoding="utf-8")  # noqa: SIM115
    logf.write(f"\n===== start {model} port={port} {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
    logf.flush()
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
    proc = subprocess.Popen(
        [sys.executable, "-u", "-m", SERVER_MODULE, "--model", model, "--port", str(port), "--preset", preset,
         *(extra_args or [])],
        stdout=logf, stderr=subprocess.STDOUT, creationflags=flags, cwd=str(ROOT_DIR))
    handle = {"proc": proc, "logf": logf, "port": port, "model": model, "preset": preset}
    _ACTIVE.append(handle)
    deadline = time.time() + wait_s
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server berhenti dini (kode {proc.returncode}); lihat {log_path}")
        if port_open(port):
            return handle
        time.sleep(0.25)
    raise RuntimeError(f"server tidak membuka port {port} dalam {wait_s}s; lihat {log_path}")


def stop_server(handle) -> dict:
    """Matikan pohon proses server: terminate -> tunggu -> kill. Kembalikan status konfirmasi."""
    import psutil

    proc, port = handle["proc"], handle["port"]
    pid = proc.pid
    try:
        root = psutil.Process(pid)
        procs = [*root.children(recursive=True), root]
    except psutil.NoSuchProcess:
        procs = []
    for p in procs:
        try:
            p.terminate()
        except psutil.NoSuchProcess:
            pass
    _gone, alive = psutil.wait_procs(procs, timeout=8)
    for p in alive:
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass
    if alive:
        psutil.wait_procs(alive, timeout=8)
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    try:
        handle["logf"].close()
    except OSError:
        pass
    deadline = time.time() + 10
    while port_open(port) and time.time() < deadline:
        time.sleep(0.25)
    if handle in _ACTIVE:
        _ACTIVE.remove(handle)
    return {"pid": pid, "pid_exists": psutil.pid_exists(pid), "port_free": not port_open(port),
            "tree_pids": [p.pid for p in procs]}


def _atexit_cleanup() -> None:
    for h in list(_ACTIVE):  # noqa: PERF101  (stop_server memodifikasi _ACTIVE)
        try:
            stop_server(h)
        except Exception as e:  # noqa: BLE001
            print(f"atexit: gagal mematikan server pid {h['proc'].pid}: {e}", file=sys.stderr)


atexit.register(_atexit_cleanup)


# ------------------------------------------------------------------ utilitas
def whisper_live_commit() -> str:
    try:
        from importlib import metadata

        raw = metadata.distribution("whisper-live").read_text("direct_url.json")
        return json.loads(raw)["vcs_info"]["commit_id"]
    except Exception:  # noqa: BLE001
        return "UNKNOWN"


def _rnd(x, n: int = 4):
    return "" if x is None or x == "" else round(float(x), n)


_SPEECH_END_CACHE: dict = {}


def speech_end_true_s(spk: str, sid: str) -> float:
    """Akhir frame aktif terakhir (make_noisy.active_mask, parameter default CLI make_noisy) pada rekaman CLEAN."""
    key = (spk, sid)
    if key not in _SPEECH_END_CACHE:
        x, sr = common.read_wav_float(common.audio_path("clean", spk, sid))
        mask, *_ = make_noisy.active_mask(x, sr, 30.0, 10.0, 10.0, 15.0, 40.0, 5, 10)
        idx = np.flatnonzero(mask)
        _SPEECH_END_CACHE[key] = float((idx[-1] + 1) / sr) if len(idx) else float(len(x) / sr)
    return _SPEECH_END_CACHE[key]


def run_one(url: str, wave: np.ndarray, spk: str, sid: str, args, native_wait_s: float) -> dict:
    """Replay satu utterance dan hitung semua kolom latency/status. Return dict hasil + pesan."""
    tail = args.tail_silence_s
    skw = {"endpoint_silence_s": args.endpoint_silence_s, "final_wait_s": args.final_wait_s,
           "vad": args.vad, "vad_threshold": args.vad_threshold, "min_speech_s": args.min_speech_s}
    r = replay_wave(url, wave, chunk_ms=args.chunk_ms, tail_silence_s=tail, native_wait_s=native_wait_s,
                    session_kw=skw)
    sess, turns, t0 = r["session"], r["turns"], r["t0"]
    se_true = speech_end_true_s(spk, sid) if spk else None
    out = {"r": r, "error": r["error"], "n_turns": len(turns)}
    texts = [t.text for t in turns if t.text]
    out["hyp_raw"] = " ".join(texts).strip()
    if r["error"] and not turns:
        out["status"] = "error"
    elif not turns:
        out["status"] = "no_speech_detected"
    elif any(t.status == "open" for t in turns):
        out["status"] = "error"
        out["error"] = out["error"] or "turn tidak final"
    elif any(t.status == "final_timeout" for t in turns):
        out["status"] = "final_timeout"
    else:
        out["status"] = "ok"
    last = turns[-1] if turns else None
    out["final_trigger"] = ",".join(t.final_trigger for t in turns)
    out["used_processed_until"] = (all(bool(t.used_processed_until) for t in turns) if turns else "")
    out["speech_end_true_s"] = se_true
    ta = sess.t_first_audio

    def rel(x):
        return (x - ta) if (x is not None and ta is not None) else None

    def after_end(x):
        return (x - (t0 + se_true)) if (x is not None and t0 is not None and se_true is not None) else None

    first_partial = next((t.t_first_partial for t in turns if t.t_first_partial is not None), None)
    out["t_first_partial_s"] = rel(first_partial)
    out["n_partials"] = sum(t.n_partials for t in turns)
    if last is not None:
        out["speech_start_s"] = turns[0].speech_start_s
        out["speech_end_detected_s"] = last.speech_end_s
        out["endpoint_s"] = last.endpoint_s
        out["t_endpoint_after_speech_end_s"] = after_end(last.t_endpoint)
        raw = after_end(last.t_final)
        out["t_final_raw_after_speech_end_s"] = raw
        out["t_final_after_speech_end_s"] = raw if out["status"] == "ok" else None
        out["t_native_commit_after_speech_end_s"] = after_end(last.t_native_commit)
        # cover: pesan qualifying pertama kapan pun (juga setelah final_wait_s); hanya bila semua turn tercover
        if all(t.t_cover is not None for t in turns):
            out["t_cover_after_speech_end_s"] = after_end(last.t_cover)
            out["hyp_cover_raw"] = " ".join(t.cover_text for t in turns if t.cover_text).strip()
        out["wall_until_final_s"] = (last.t_final - r["t_wall0"]) if last.t_final else None
    out["wall_s"] = r["wall_s"]
    out["ready_s"] = r.get("ready_s")
    out["send_lag_max_s"] = r["send_lag_max_s"]
    out["n_msgs"] = r["n_msgs"]
    out["messages"] = [{"t": round(t - t0, 4), "msg": m} for t, m in sess.msgs] if t0 else []
    out["turns_info"] = [t.info() for t in turns]
    return out


def parse_presets(spec: str) -> list[str]:
    """'both' = dua preset lama; 'all' = semua; atau daftar dipisah koma (urutan dipertahankan, tanpa duplikat)."""
    if spec == "both":
        return list(LEGACY_BOTH)
    if spec == "all":
        return list(PRESETS)
    out = []
    for p in (x.strip() for x in spec.split(",")):
        if p not in PRESETS:
            raise SystemExit(f"preset tidak dikenal: {p!r}; pilihan: {', '.join(PRESETS)} | both | all")
        if p not in out:
            out.append(p)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", choices=[*MODELS, "both"], default="both")
    ap.add_argument("--preset", default="whisperlive_default",
                    help="preset server: satu nama, daftar dipisah koma (mis. k3like,guard_ngram), 'both' "
                         f"(= {', '.join(LEGACY_BOTH)}) atau 'all' (= {', '.join(PRESETS)}); dijalankan berurutan")
    ap.add_argument("--run-index", type=int, default=1,
                    help="nomor pengulangan run (kolom run_index); pakai out-name berbeda per run")
    ap.add_argument("--dataset", choices=["dev", "test"], default="dev",
                    help="label dataset (kolom dataset): dev = spk01, test = spk02-05")
    ap.add_argument("--speakers", nargs="+", default=None, help="default: semua di recordings")
    ap.add_argument("--conditions", nargs="+", default=list(common.CONDITIONS), choices=common.CONDITIONS)
    ap.add_argument("--ids", nargs="+", default=None, help="subset id kalimat")
    ap.add_argument("--limit", type=int, default=None, help="maks kalimat per pembicara")
    ap.add_argument("--port", type=int, default=9090)
    ap.add_argument("--chunk-ms", type=int, default=100)
    ap.add_argument("--endpoint-silence-s", type=float, default=0.8, help="hening T setelah ucapan = endpoint")
    ap.add_argument("--final-wait-s", type=float, default=3.0,
                    help="maks detik setelah endpoint menunggu pesan dengan processed_until_s >= akhir ucapan")
    ap.add_argument("--native-wait-s", type=float, default=0.0,
                    help="setelah final, terus kirim hening sampai maks detik ini menunggu komit native "
                         "(pembanding); 0 = tidak menunggu")
    ap.add_argument("--tail-silence-s", type=float, default=None,
                    help="hening maksimum sesudah WAV, sama untuk semua file; default = endpoint_silence_s + "
                         "final_wait_s + 0.5 (+ native_wait_s). Pengiriman berhenti lebih awal bila selesai.")
    ap.add_argument("--vad", choices=["silero", "energy"], default="silero")
    ap.add_argument("--vad-threshold", type=float, default=0.5)
    ap.add_argument("--min-speech-s", type=float, default=0.25)
    ap.add_argument("--timeout", "--timeout-s", dest="timeout_s", type=float, default=None,
                    help="(kompatibilitas) tidak dipakai; batas diatur --final-wait-s/--tail-silence-s")
    ap.add_argument("--cpu-threads", type=int, default=None, help="diteruskan ke streaming_server.py")
    ap.add_argument("--instrument-log", action="store_true",
                    help="server menulis log instrumentasi ke <results-dir>/instrument_<model>_<preset>.jsonl")
    ap.add_argument("--no-warmup", action="store_true", help="lewati utterance pemanasan per (model, preset)")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--out-name", default="streaming_asr.csv")
    ap.add_argument("--messages-name", default="streaming_messages.jsonl")
    args = ap.parse_args()
    if args.tail_silence_s is None:
        args.tail_silence_s = round(args.endpoint_silence_s + args.final_wait_s + 0.5 + args.native_wait_s, 6)

    results_dir = Path(args.results_dir) if args.results_dir else common.RESULTS / (args.tag or "default")
    models = list(MODELS) if args.model == "both" else [args.model]
    presets = parse_presets(args.preset)
    speakers = args.speakers or common.list_speakers()
    sentences = common.load_sentences()
    if args.ids:
        sentences = [s for s in sentences if s["id"] in set(args.ids)]
    items = []
    for spk in speakers:
        sel = [s for s in sentences if common.audio_path("clean", spk, s["id"]).is_file()]
        if args.limit:
            sel = sel[: args.limit]
        for s in sel:
            for cond in args.conditions:
                p = common.audio_path(cond, spk, s["id"])
                if not p.is_file():
                    print(f"PERINGATAN: tidak ada {p}", file=sys.stderr)
                    continue
                items.append((spk, s, cond, p))
    if not items:
        print("Tidak ada audio ditemukan.", file=sys.stderr)
        return 1

    log = common.progress_logger("eval_streaming")
    total = len(items) * len(models) * len(presets)
    print(f"PID-log: {log.path}; {len(items)} audio x {len(models)} model x {len(presets)} preset = {total}",
          flush=True)
    normalizer = common.get_whisper_normalizer()
    url = f"ws://{HOST}:{args.port}"
    results_dir.mkdir(parents=True, exist_ok=True)
    msg_path = results_dir / args.messages_name
    run_sfx = "" if args.run_index == 1 else f"_run{args.run_index}"  # jangan menimpa log run lain
    rows, stops, warmups = [], {}, {}
    done = 0
    interrupted = None
    with open(msg_path, "w", encoding="utf-8") as mf:
        try:
            for mname in models:
                for preset in presets:
                    tagk = f"{mname}/{preset}"
                    extra = []
                    if args.cpu_threads is not None:
                        extra += ["--cpu-threads", str(args.cpu_threads)]
                    if args.instrument_log:
                        extra += ["--instrument-log", str(results_dir / f"instrument_{mname}_{preset}{run_sfx}.jsonl")]
                    handle = start_server(mname, args.port, common.LOG_DIR / f"eval_streaming_server_{mname}.log",
                                          preset=preset, extra_args=extra)
                    print(f"server {tagk} pid={handle['proc'].pid} siap di port {args.port}", flush=True)
                    try:
                        if not args.no_warmup:
                            spk0, s0, cond0, p0 = items[0]
                            w0, _ = common.read_wav_float(p0)
                            t = time.perf_counter()
                            wr = run_one(url, w0, spk0, s0["id"], args, args.native_wait_s)
                            warmups[tagk] = {"speaker": spk0, "id": s0["id"], "condition": cond0,
                                             "seconds": time.perf_counter() - t, "ready_s": wr.get("ready_s"),
                                             "status": wr["status"]}
                            print(f"warm-up {tagk}: {warmups[tagk]}", flush=True)
                        for spk, s, cond, p in items:
                            wave, sr = common.read_wav_float(p)
                            if sr != common.SAMPLE_RATE:
                                raise ValueError(f"{p}: sample rate {sr} != {common.SAMPLE_RATE}")
                            if wave.ndim != 1:
                                raise ValueError(f"{p}: bukan mono")
                            dur = len(wave) / sr
                            r = run_one(url, wave, spk, s["id"], args, args.native_wait_s)
                            ref = s["reference_text"]
                            mf.write(json.dumps({"speaker": spk, "id": s["id"], "condition": cond, "model": mname,
                                                 "preset": preset, "run_index": args.run_index,
                                                 "dataset": args.dataset, "status": r["status"],
                                                 "final_trigger": r["final_trigger"], "turns": r["turns_info"],
                                                 "messages": r["messages"]}, ensure_ascii=False) + "\n")
                            mf.flush()
                            tf = r.get("t_final_after_speech_end_s")
                            rows.append({
                                "speaker": spk, "id": s["id"], "intent": s["intent"], "group": s["group"],
                                "condition": cond, "model": mname, "preset": preset,
                                "run_index": args.run_index, "dataset": args.dataset,
                                "hyp_raw": r["hyp_raw"], "hyp_norm": normalizer(r["hyp_raw"]).strip(),
                                "ref_norm": normalizer(ref).strip(), "reference_text": ref,
                                "audio_duration_s": round(dur, 6), "tail_silence_s": args.tail_silence_s,
                                "endpoint_silence_s": args.endpoint_silence_s, "final_wait_s": args.final_wait_s,
                                "native_wait_s": args.native_wait_s,
                                "t_first_partial_s": _rnd(r.get("t_first_partial_s")),
                                "t_final_after_end_s": _rnd(tf),
                                "t_final_after_speech_end_s": _rnd(tf),
                                "t_final_raw_after_speech_end_s": _rnd(r.get("t_final_raw_after_speech_end_s")),
                                "t_endpoint_after_speech_end_s": _rnd(r.get("t_endpoint_after_speech_end_s")),
                                "t_native_commit_after_speech_end_s": _rnd(r.get("t_native_commit_after_speech_end_s")),
                                "t_cover_after_speech_end_s": _rnd(r.get("t_cover_after_speech_end_s")),
                                "hyp_cover_raw": r.get("hyp_cover_raw", ""),
                                "hyp_cover_norm": (normalizer(r["hyp_cover_raw"]).strip()
                                                   if r.get("hyp_cover_raw") is not None else ""),
                                "speech_end_true_s": _rnd(r["speech_end_true_s"]),
                                "speech_start_s": _rnd(r.get("speech_start_s")),
                                "speech_end_detected_s": _rnd(r.get("speech_end_detected_s")),
                                "endpoint_s": _rnd(r.get("endpoint_s")), "n_turns": r["n_turns"],
                                "n_partials": r["n_partials"], "status": r["status"],
                                "final_trigger": r["final_trigger"], "used_processed_until": r["used_processed_until"],
                                "ready_s": _rnd(r.get("ready_s")), "wall_until_final_s": _rnd(r.get("wall_until_final_s")),
                                "wall_s": _rnd(r["wall_s"]), "send_lag_max_s": _rnd(r["send_lag_max_s"]),
                                "n_msgs": r["n_msgs"],
                                "audio_path": p.resolve().relative_to(common.ROOT).as_posix(),
                                "error": r["error"],
                            })
                            done += 1
                            log(done, total, f"{tagk} {cond} {spk}/{s['id']} {r['status']} final={_rnd(tf)}")
                    finally:
                        stops[tagk] = stop_server(handle)
                        print(f"server {tagk} dihentikan: {stops[tagk]}", flush=True)
        except BaseException as e:  # (Ctrl+C/exception: simpan sebagian lalu lempar ulang)
            interrupted = f"{type(e).__name__}: {e}"
            raise
        finally:
            if rows:
                meta = {
                    "script": "eval_cs/eval_streaming.py", "client_package": "streaming_client (tanpa whisper_live)",
                    "whisper_live_commit": whisper_live_commit(),
                    "whisper_live_commit_expected": "f26bdd5294ace7d31020ca00e04e7b14c2b7d954",
                    "server_script": "python -m asr_server.server (cwd ROOT; melewati eval_cs/streaming_server.py)", "server_host": HOST, "server_port": args.port,
                    "server_run_args": {**ss.SERVER_RUN_ARGS, "faster_whisper_custom_model_path":
                                        {m: str(ss.MODEL_DIRS[m]) for m in models}},
                    "server_effective_from_code": ss.SERVER_EFFECTIVE,
                    "preset_kwargs": {p: _PRESET_KWARGS[p] for p in presets},
                    "server_transcribe_defaults_from_code": SERVER_TRANSCRIBE_DEFAULTS,
                    "client_options": CLIENT_OPTIONS, "audio_wire_format": "float32 little-endian mono 16 kHz",
                    "chunk_ms": args.chunk_ms, "tail_silence_s": args.tail_silence_s,
                    "endpoint_silence_s": args.endpoint_silence_s, "final_wait_s": args.final_wait_s,
                    "native_wait_s": args.native_wait_s, "vad": args.vad, "vad_threshold": args.vad_threshold,
                    "min_speech_s": args.min_speech_s, "presets": presets, "run_index": args.run_index,
                    "dataset": args.dataset, "cpu_threads_arg": args.cpu_threads,
                    "final_definition": (
                        "VAD klien (silero 512 sampel; hening >= endpoint_silence_s setelah ucapan >= min_speech_s) "
                        "menentukan speech_end (detik aliran) dan endpoint. final = teks (semua segmen giliran, "
                        "completed+pending, dedup start/end/text, strip, ' '.join) dari pesan server pertama dengan "
                        "processed_until_s >= speech_end; t_final = max(waktu terima, waktu endpoint). Bila field "
                        "tidak ada: pesan dengan end segmen terakhir >= speech_end - 0.5 (used_processed_until=False). "
                        "Tidak ada pesan dalam final_wait_s setelah endpoint -> final_timeout, teks = pesan terakhir. "
                        "Tanpa speech terdeteksi -> no_speech_detected. t_final_after_speech_end_s = t_final - (t0 + "
                        "speech_end_true_s), t0 = chunk pertama dikirim, speech_end_true_s dari active_mask rekaman "
                        "CLEAN (param default make_noisy); hanya diisi bila status ok; nilai mentah di "
                        "t_final_raw_after_speech_end_s. t_final_after_end_s = salinan (kompatibilitas summarize). "
                        "Pada file dengan beberapa giliran: hyp = gabungan teks giliran, latency dari giliran terakhir, "
                        "n_turns dicatat."),
                    "pacing": "chunk k dikirim pada t0 + k*chunk_ms (jadwal absolut); berhenti kirim bila semua giliran "
                              "final (dan native teramati/native_wait_s habis) setelah WAV selesai",
                    "model_dirs": {m: str(ss.MODEL_DIRS[m]) for m in models},
                    "warmup": warmups, "server_stops": stops, "interrupted": interrupted,
                    "speakers": speakers, "conditions": args.conditions, "models": models,
                    "ids": args.ids, "limit": args.limit, "venv_python": sys.executable,
                    "messages_file": args.messages_name,
                }
                out = results_dir / args.out_name
                common.write_results(rows, out, meta=meta, cpu_threads=SERVER_CPU_THREADS)
                print(f"Tulis {len(rows)} baris -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
