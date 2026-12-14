"""Satu perintah: server ASR + backend + browser (+ RoBERTa intent dan balasan template).

    eval_cs/.venv-eval/Scripts/python.exe -m app.run --model finetuned [--input-wav a.wav b.wav ...]
    eval_cs/.venv-eval/Scripts/python.exe -m app.run --text-file kalimat.txt     (uji teks: tanpa mic/ASR/browser)

Ctrl+C (atau tombol Quit di UI) mematikan sesi, backend, dan seluruh pohon proses server ASR.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    from asr_server.presets import PRESETS  # data murni, tanpa whisper_live

    ap = argparse.ArgumentParser(prog="python -m app.run", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None,
                    help="finetuned | baseline | path direktori model CT2 (diteruskan ke asr_server); wajib kecuali "
                         "--text-file")
    ap.add_argument("--preset", choices=list(PRESETS), default="guard_ngram",
                    help="preset decoding asr_server (default guard_ngram = konfigurasi terkunci evaluasi)")
    ap.add_argument("--endpoint-silence-s", type=float, default=0.8, help="hening akhir giliran T (default 0.8)")
    ap.add_argument("--endpoint-hold-s", type=float, default=0.7,
                    help="tambahan hening bila partial berakhir dengan kata gantung seperti 'want', 'to', 'my' "
                         "(default 0.7; 0 = mati, endpoint tetap --endpoint-silence-s)")
    ap.add_argument("--final-wait-s", type=float, default=3.0, help="timeout final setelah endpoint (default 3.0)")
    ap.add_argument("--vad", choices=["silero", "energy"], default="silero", help="VAD endpointing klien")
    ap.add_argument("--input-wav", nargs="+", default=None,
                    help="mode replay tanpa mic: tiap Start memutar file berikutnya secepat waktu nyata")
    ap.add_argument("--device", default=None, help="indeks/nama perangkat input sounddevice (default: mic default)")
    ap.add_argument("--source", choices=["mic", "browser"], default="mic",
                    help="mic = sounddevice di laptop (default, perilaku lama); browser = audio dari tab browser "
                         "lewat WebSocket (getUserMedia). --input-wav mengganti keduanya dengan replay WAV")
    ap.add_argument("--host", default="127.0.0.1",
                    help="alamat bind backend (default 127.0.0.1; Space: 0.0.0.0)")
    ap.add_argument("--hosting", action="store_true",
                    help="mode hosting (Hugging Face Space): wajib --source browser; tombol Quit disembunyikan dan "
                         "ditolak, --save-audio dilarang, banner privasi, kunci satu pengguna")
    ap.add_argument("--public-url", default=None,
                    help="opsional, hanya dokumentasi: URL publik (mis. Cloudflare quick tunnel) yang dicatat di log "
                         "sesi (app_start.public_url); tidak mengubah perilaku apa pun")
    ap.add_argument("--lock-idle-s", type=float, default=180.0,
                    help="sumber browser: kunci satu pengguna lepas setelah N detik tanpa audio (default 180)")
    ap.add_argument("--idle-end-s", type=float, default=120.0,
                    help="sesi berakhir sendiri setelah N detik tanpa ucapan (hening, muted, atau ditinggal; "
                         "default 120, 0 = tidak pernah)")
    ap.add_argument("--port", type=int, default=8765, help="port UI/backend (default 8765)")
    ap.add_argument("--asr-port", type=int, default=9090, help="port server ASR (default 9090)")
    ap.add_argument("--cpu-threads", type=int, default=None, help="diteruskan ke asr_server (default: tidak diatur)")
    ap.add_argument("--no-browser", action="store_true", help="jangan membuka browser otomatis")
    ap.add_argument("--save-audio", action="store_true",
                    help="simpan audio sesi ke logs/audio/ (HANYA dengan izin peserta; default mati)")
    ap.add_argument("--log-dir", default=None, help="default <repo>/logs")
    g = ap.add_argument_group("intent + balasan (Tahap B)")
    g.add_argument("--confidence-threshold", type=float, default=0.8,
                   help="confidence < ambang -> balasan low_confidence (default 0.8: keputusan mahasiswa dari DEV "
                        "spk01, lihat README.md)")
    g.add_argument("--echo-number", action=argparse.BooleanOptionalAction, default=True,
                   help="sisipkan nomor (>= 4 digit) dari teks final ke balasan intent pesanan/invoice/refund "
                        "(default ON; --no-echo-number untuk mematikan)")
    g.add_argument("--replies", default=str(Path(__file__).resolve().parent / "replies.json"),
                   help="file template balasan (default app/replies.json)")
    g.add_argument("--dialogue", action=argparse.BooleanOptionalAction, default=True,
                   help="percakapan lanjutan demo di aplikasi live (default ON): tanya nomor pesanan, kartu pesanan "
                        "demo, simulasi agen, goodbye mengakhiri sesi. --no-dialogue = balasan satu giliran saja "
                        "(seperti mode teks dan evaluasi)")
    g.add_argument("--intent-threads", type=int, default=4, help="torch.set_num_threads untuk RoBERTa (default 4)")
    g.add_argument("--text-file", default=None,
                   help="mode uji teks: satu kalimat per baris -> intent + balasan, tanpa mic/ASR/browser")
    g.add_argument("--text-out", default=None, help="mode uji teks: tulis hasil JSON ke file ini")
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.text_file:
        from .textmode import run_text

        return run_text(args)
    if not args.model:
        ap.error("--model wajib (kecuali mode --text-file)")
    if args.source == "browser" and args.input_wav:
        ap.error("--source browser tidak bisa digabung dengan --input-wav")
    if args.hosting:
        if args.source != "browser":
            ap.error("--hosting membutuhkan --source browser")
        if args.save_audio:
            ap.error("--save-audio dinonaktifkan di mode hosting (audio pengguna tidak boleh disimpan)")
    if args.device is not None and str(args.device).isdigit():
        args.device = int(args.device)
    if args.save_audio:
        print("[app] PERHATIAN: --save-audio aktif. Audio disimpan ke logs/audio/. Pakai hanya dengan izin peserta.",
              flush=True)
    from .backend import serve

    return serve(args)


if __name__ == "__main__":
    sys.exit(main())
