"""Perekam kalimat evaluasi customer service dari mic laptop.

Pemakaian (dari root repo):
    .venv/Scripts/python.exe eval_cs/record.py --list-devices
    .venv/Scripts/python.exe eval_cs/record.py --speaker spk01 [--device 1]
    .venv/Scripts/python.exe eval_cs/record.py --speaker spk01 --redo cs07

Yang ditampilkan ke pembicara adalah kolom reference_text (teks seperti diucapkan), ditambah
petunjuk cara membaca angka (kolom read_hint) untuk kalimat group contains_number. Angka
ditampilkan dalam ejaan per digit (48213 -> "four eight two one three"); WAV tetap dinilai
terhadap reference_text yang memakai angka.

Alur per kalimat: kalimat ditampilkan -> Enter mulai rekam -> Enter berhenti -> WAV disimpan
(16 kHz, mono, PCM 16-bit) ke eval_cs/recordings/<speaker>/<id>.wav. Setelah itu:
    Enter = lanjut, r = ulang kalimat ini, p = putar ulang, q = keluar.
Kalimat yang WAV-nya sudah ada dilewati, jadi menjalankan ulang perintah yang sama akan
melanjutkan dari kalimat yang belum direkam. Metadata (speaker_id, perangkat mic, tanggal sesi,
info tiap rekaman) ditulis ke eval_cs/recordings/<speaker>/session.json.
"""

import argparse
import csv
import hashlib
import json
import os
import queue
import re
import sys
from datetime import datetime
from math import gcd
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

TARGET_SR = 16000
HERE = Path(__file__).resolve().parent
DEFAULT_SENTENCES = HERE / "sentences.csv"
DEFAULT_OUT = HERE / "recordings"
# Dipakai bila kolom read_hint kosong untuk kalimat group contains_number.
NUMBER_HINT_MISSING = "BELUM DIPUTUSKAN - jangan rekam kalimat ini dulu (tekan s)"
DIGIT_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]


def display_text(ref: str) -> str:
    """Angka ditampilkan sebagai ejaan per digit agar cara baca seragam (48213 -> four eight ...)."""
    return re.sub(r"\d+", lambda m: " ".join(DIGIT_WORDS[int(d)] for d in m.group(0)), ref)


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def load_sentences(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json_atomic(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def device_info(device: int | None) -> dict:
    idx = sd.default.device[0] if device is None else device
    info = sd.query_devices(idx)
    if info["max_input_channels"] < 1:
        sys.exit(f"Perangkat {idx} bukan input (max_input_channels 0).")
    hostapi = sd.query_hostapis(info["hostapi"])["name"]
    return {
        "index": int(info["index"]) if "index" in info else int(idx),
        "name": info["name"],
        "hostapi": hostapi,
        "default_samplerate": info["default_samplerate"],
    }


def pick_samplerate(device: int) -> int:
    """Pakai 16 kHz bila didukung perangkat; jika tidak, rate bawaan lalu di-resample."""
    try:
        sd.check_input_settings(device=device, channels=1, samplerate=TARGET_SR, dtype="int16")
        return TARGET_SR
    except (sd.PortAudioError, ValueError):
        return int(sd.query_devices(device)["default_samplerate"])


def to_target(audio: np.ndarray, sr: int) -> np.ndarray:
    if sr == TARGET_SR:
        return audio.astype(np.int16)
    from scipy.signal import resample_poly

    g = gcd(sr, TARGET_SR)
    y = resample_poly(audio.astype(np.float64), TARGET_SR // g, sr // g)
    return np.clip(np.round(y), -32768, 32767).astype(np.int16)


def record_until_enter(device: int, sr: int) -> np.ndarray:
    q: queue.Queue = queue.Queue()
    status_msgs: list[str] = []

    def callback(indata, frames, time_info, status):
        if status:
            status_msgs.append(str(status))
        q.put(indata.copy())

    with sd.InputStream(device=device, channels=1, samplerate=sr, dtype="int16", callback=callback):
        input("  [MEREKAM] ... tekan Enter untuk berhenti ")
    chunks = []
    while not q.empty():
        chunks.append(q.get())
    if status_msgs:
        print(f"  peringatan stream audio: {sorted(set(status_msgs))}")
    if not chunks:
        return np.zeros(0, dtype=np.int16)
    return np.concatenate(chunks)[:, 0]


def check_levels(audio: np.ndarray) -> dict:
    dur = len(audio) / TARGET_SR
    peak = int(np.abs(audio.astype(np.int32)).max()) if len(audio) else 0
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2))) if len(audio) else 0.0
    warn = []
    if dur < 0.5:
        warn.append("terlalu pendek (< 0.5 s)")
    if peak >= 32767:
        warn.append("clipping (puncak mentok), jauhkan mic atau pelankan suara")
    if peak < 1000:
        warn.append("sangat pelan (puncak < 1000), cek mic / dekatkan")
    return {"duration_s": round(dur, 3), "peak": peak, "rms": round(rms, 1), "warnings": warn}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speaker", help="speaker_id, misalnya spk01 (huruf/angka/_/-)")
    ap.add_argument("--device", type=int, default=None, help="indeks perangkat input (lihat --list-devices)")
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--redo", metavar="ID", help="rekam ulang satu id (menimpa WAV-nya), lalu keluar")
    ap.add_argument("--sentences", type=Path, default=DEFAULT_SENTENCES)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--limit", type=int, default=None, help="maksimal kalimat di sesi ini (untuk uji)")
    args = ap.parse_args()

    if args.list_devices:
        print(sd.query_devices())
        print(f"default input: {sd.default.device[0]}")
        return
    if not args.speaker or not re.fullmatch(r"[A-Za-z0-9_-]+", args.speaker):
        ap.error("--speaker wajib, hanya huruf/angka/_/-")

    sentences = load_sentences(args.sentences)
    ids = [s["id"] for s in sentences]
    dev = device_info(args.device)
    sr = pick_samplerate(dev["index"])

    spk_dir = args.out / args.speaker
    spk_dir.mkdir(parents=True, exist_ok=True)
    meta_path = spk_dir / "session.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {
        "speaker_id": args.speaker,
        "sentences_file": args.sentences.name,
        "sentences_sha256": sha256(args.sentences),
        "format": {"samplerate": TARGET_SR, "channels": 1, "subtype": "PCM_16"},
        "sessions": [],
        "recordings": {},
    }
    if meta.get("sentences_sha256") != sha256(args.sentences):
        print("PERINGATAN: sentences.csv berbeda dari yang dipakai sesi sebelumnya speaker ini.")
    meta["sessions"].append({
        "started_at": now(),
        "device": dev,
        "capture_samplerate": sr,
        "resampled_to_16k": sr != TARGET_SR,
    })
    write_json_atomic(meta_path, meta)

    if args.redo:
        if args.redo not in ids:
            sys.exit(f"id {args.redo} tidak ada di {args.sentences.name}")
        todo = [s for s in sentences if s["id"] == args.redo]
    else:
        todo = [s for s in sentences if not (spk_dir / f"{s['id']}.wav").exists()]
    if args.limit is not None:
        todo = todo[: args.limit]

    done_n = sum((spk_dir / f"{i}.wav").exists() for i in ids)
    print(f"speaker: {args.speaker} | mic: [{dev['index']}] {dev['name']} ({dev['hostapi']}) | "
          f"rate rekam {sr} Hz -> simpan {TARGET_SR} Hz mono int16")
    print(f"sudah direkam: {done_n}/{len(ids)}; sesi ini: {len(todo)} kalimat. Ctrl+C untuk keluar kapan saja.\n")

    i = 0
    try:
        while i < len(todo):
            s = todo[i]
            pos = ids.index(s["id"]) + 1
            print(f"[{pos}/{len(ids)}] {s['id']}  ({s['intent']})")
            print(f"    >>  {display_text(s['reference_text'])}")
            if s.get("group") == "contains_number":
                hint = (s.get("read_hint") or "").strip() or NUMBER_HINT_MISSING
                print(f"    ({hint})")
            print()
            cmd = input("  Enter = mulai rekam, s = lewati, q = keluar: ").strip().lower()
            if cmd == "q":
                break
            if cmd == "s":
                i += 1
                print()
                continue
            audio = to_target(record_until_enter(dev["index"], sr), sr)
            wav = spk_dir / f"{s['id']}.wav"
            sf.write(wav, audio, TARGET_SR, subtype="PCM_16")
            lv = check_levels(audio)
            meta["recordings"][s["id"]] = {
                "file": wav.name,
                "recorded_at": now(),
                "device_name": dev["name"],
                "session_index": len(meta["sessions"]) - 1,
                **lv,
            }
            write_json_atomic(meta_path, meta)
            print(f"  tersimpan {wav.name}: {lv['duration_s']} s, puncak {lv['peak']}, rms {lv['rms']}")
            for w in lv["warnings"]:
                print(f"  ! {w}")

            while True:
                nxt = input("  Enter = lanjut, r = ulang, p = putar, q = keluar: ").strip().lower()
                if nxt == "p":
                    sd.play(audio, TARGET_SR)
                    sd.wait()
                    continue
                break
            if nxt == "r":
                print()
                continue
            if nxt == "q":
                break
            i += 1
            print()
    except (KeyboardInterrupt, EOFError):
        print("\nDihentikan.")
    finally:
        meta["sessions"][-1]["ended_at"] = now()
        write_json_atomic(meta_path, meta)

    done_n = sum((spk_dir / f"{i}.wav").exists() for i in ids)
    print(f"Selesai. Sudah direkam: {done_n}/{len(ids)}. Metadata: {meta_path}")


if __name__ == "__main__":
    main()
