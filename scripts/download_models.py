"""Download the models from the Hugging Face Hub into artifacts/ (same paths the app expects) and verify sha256.

    eval_cs/.venv-eval/Scripts/python.exe scripts/download_models.py [--repo-id OWNER/NAME] [--revision REV]
        [--no-baseline] [--with-normalizer] [--with-hf-model] [--verify-only]

Hub repo layout (one model repo)          ->  local path (relative to the repo root)
  ct2_finetuned/<file>                      ->  artifacts/asr/k2/run/artifacts/ct2_model/<file>
  ct2_baseline/<file>                       ->  artifacts/asr/k2/run/artifacts/ct2_baseline/<file>
  roberta_intent/<file> (except label map)  ->  artifacts/roberta-base-gpu/seed_42/model/<file>
  roberta_intent/label_mapping.json         ->  artifacts/roberta-base-gpu/label_mapping.json
  whisper_normalizer/normalizer.json        ->  artifacts/asr/k2/run/artifacts/hf_model/normalizer.json  (optional;
                                               only the evaluation scripts in eval_cs/ need it, not the app)
  hf_finetuned/<file>                       ->  artifacts/asr/k2/run/artifacts/hf_model/<file>  (optional; fine-tuned
                                               Whisper in Transformers format, fp32 weights, 282 MiB; not used by the app;
                                               training_args.bin is not published)

Every file is checked against the sha256 list below (the hashes of the files the app was tested with). A file whose
hash does not match is deleted and the script exits with status 1. Files already present with the right hash are
not downloaded again. --verify-only checks the local files and downloads nothing.

Uses huggingface_hub (already in eval_cs/.venv-eval). Public repos need no login.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO_ID = "jevonjustin/SpeechRecognition_cs-voice-models"

K2 = "artifacts/asr/k2/run/artifacts"
ROBERTA = "artifacts/roberta-base-gpu"

# group -> list of (path in hub repo, local path, sha256, bytes)
FILES: dict[str, list[tuple[str, str, str, int]]] = {
    "ct2_finetuned": [
        ("ct2_finetuned/model.bin", f"{K2}/ct2_model/model.bin",
         "c0a25504f2a38f7c627ce914fd4053c47cb51f3b7466564daeb7082cf30ef319", 76396161),
        ("ct2_finetuned/config.json", f"{K2}/ct2_model/config.json",
         "48089efbd589828d0d8e7c7869c4ea9c28e81d0a5e62e2191218e772fe1543b5", 2238),
        ("ct2_finetuned/tokenizer.json", f"{K2}/ct2_model/tokenizer.json",
         "287537d5be89a39bd18e7e3875ad9900faa668493fb759392b8f52a492eca5db", 3855707),
        ("ct2_finetuned/vocabulary.json", f"{K2}/ct2_model/vocabulary.json",
         "4dadfee7c4a871665f65c06037f5f5ec893fb2d7f5eb4cf11063618e31dbe11a", 825480),
        ("ct2_finetuned/preprocessor_config.json", f"{K2}/ct2_model/preprocessor_config.json",
         "994838f1fa6462c8b9b3c90edada831f11f3dd8b4664634e18f4694d005c9dbf", 356),
        ("ct2_finetuned/export_complete.json", f"{K2}/ct2_model/export_complete.json",
         "49e6121b3bf30a4e0f2c523913ddc5534591a037dcfacd9be9ac01bacb3744ec", 354),
    ],
    "ct2_baseline": [
        ("ct2_baseline/model.bin", f"{K2}/ct2_baseline/model.bin",
         "4ed9e9b5ff94611603854e0abf79badb1d9f3ae3a4b1f3537d93a116e31db33f", 76396161),
        ("ct2_baseline/config.json", f"{K2}/ct2_baseline/config.json",
         "48089efbd589828d0d8e7c7869c4ea9c28e81d0a5e62e2191218e772fe1543b5", 2238),
        ("ct2_baseline/tokenizer.json", f"{K2}/ct2_baseline/tokenizer.json",
         "287537d5be89a39bd18e7e3875ad9900faa668493fb759392b8f52a492eca5db", 3855707),
        ("ct2_baseline/vocabulary.json", f"{K2}/ct2_baseline/vocabulary.json",
         "4dadfee7c4a871665f65c06037f5f5ec893fb2d7f5eb4cf11063618e31dbe11a", 825480),
        ("ct2_baseline/preprocessor_config.json", f"{K2}/ct2_baseline/preprocessor_config.json",
         "994838f1fa6462c8b9b3c90edada831f11f3dd8b4664634e18f4694d005c9dbf", 356),
        ("ct2_baseline/export_complete.json", f"{K2}/ct2_baseline/export_complete.json",
         "5db0ad10334073c430c65a93d465b3808fa503952ba45b464848968cefecfe2e", 372),
    ],
    "roberta_intent": [
        ("roberta_intent/model.safetensors", f"{ROBERTA}/seed_42/model/model.safetensors",
         "f7766d709d9175b1dfd512189c3b8eab0f8bf4636438b8660e27072fb68a4e01", 498689724),
        ("roberta_intent/config.json", f"{ROBERTA}/seed_42/model/config.json",
         "94fd15cfa62de4eef769f2a7c8007454ffc67209af3b9652143103aa28ea3adb", 2294),
        ("roberta_intent/tokenizer.json", f"{ROBERTA}/seed_42/model/tokenizer.json",
         "234581f9bcc7f5a1be619e5b3d5366359e5d1ef15769ea311a5584f6fa650831", 3558739),
        ("roberta_intent/tokenizer_config.json", f"{ROBERTA}/seed_42/model/tokenizer_config.json",
         "aa6a8a3f069d2d98c09444ee3f9671d64c29ce647473dccd78169b10c490d359", 388),
        ("roberta_intent/label_mapping.json", f"{ROBERTA}/label_mapping.json",
         "9203955f8d5e53a51606eb5e5bd7c7f8da96b9b858ef7b9c08895ebe086722be", 1615),
    ],
    "whisper_normalizer": [
        ("whisper_normalizer/normalizer.json", f"{K2}/hf_model/normalizer.json",
         "bf1c507dc8724ca9cf9903640dacfb69dae2f00edee4f21ceba106a7392f26dd", 52666),
    ],
    "hf_finetuned": [
        ("hf_finetuned/added_tokens.json", f"{K2}/hf_model/added_tokens.json",
         "560be47bea388757f8d4cc185c5d82067426cbb6361e38016dd90ddc01ab203a", 34604),
        ("hf_finetuned/config.json", f"{K2}/hf_model/config.json",
         "c68793a93e8e439508f2a09dc172e083797497b0aa1444af39e5d3a29d0f5b25", 1239),
        ("hf_finetuned/generation_config.json", f"{K2}/hf_model/generation_config.json",
         "7be18f5818fea7e18d202fd969ed783b5c8e4e8a25ea8457856b53029a4f1346", 1556),
        ("hf_finetuned/merges.txt", f"{K2}/hf_model/merges.txt",
         "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5", 456318),
        ("hf_finetuned/model.safetensors", f"{K2}/hf_model/model.safetensors",
         "13613aea0b611e7572f96987a885d698ae6879d242415ec72e4bbfffc61f6f69", 290401888),
        ("hf_finetuned/normalizer.json", f"{K2}/hf_model/normalizer.json",
         "bf1c507dc8724ca9cf9903640dacfb69dae2f00edee4f21ceba106a7392f26dd", 52666),
        ("hf_finetuned/preprocessor_config.json", f"{K2}/hf_model/preprocessor_config.json",
         "994838f1fa6462c8b9b3c90edada831f11f3dd8b4664634e18f4694d005c9dbf", 356),
        ("hf_finetuned/special_tokens_map.json", f"{K2}/hf_model/special_tokens_map.json",
         "98bdf3ec5b32e31575b02f64b0a32bde7c0449075d34484a7df9bdd3cdeb9fb9", 2173),
        ("hf_finetuned/tokenizer.json", f"{K2}/hf_model/tokenizer.json",
         "287537d5be89a39bd18e7e3875ad9900faa668493fb759392b8f52a492eca5db", 3855707),
        ("hf_finetuned/tokenizer_config.json", f"{K2}/hf_model/tokenizer_config.json",
         "7498445adabf4fd836db90b0f0d979ca9dc0b543528e5d9f1912430a5879e212", 282692),
        ("hf_finetuned/vocab.json", f"{K2}/hf_model/vocab.json",
         "3ba3c3109ff33976c4bd966589c11ee14fcaa1f4c9e5e154c2ed7f99d80709e7", 798156),
    ],
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_ok(local: Path, sha: str, size: int) -> bool:
    return local.is_file() and local.stat().st_size == size and sha256_file(local) == sha


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo-id", default=DEFAULT_REPO_ID, help=f"Hub model repo (default {DEFAULT_REPO_ID})")
    ap.add_argument("--revision", default=None, help="branch, tag or commit of the Hub repo (default: main)")
    ap.add_argument("--no-baseline", action="store_true", help="skip ct2_baseline (only needed for --model baseline)")
    ap.add_argument("--with-normalizer", action="store_true",
                    help="also fetch whisper_normalizer/normalizer.json (needed by eval_cs/ WER scripts only)")
    ap.add_argument("--with-hf-model", action="store_true",
                    help="also fetch hf_finetuned/ (fine-tuned Whisper, Transformers format, 277 MB; not used by the app)")
    ap.add_argument("--verify-only", action="store_true", help="check local files against the hash list only")
    args = ap.parse_args()

    groups = ["ct2_finetuned", "roberta_intent"]
    if not args.no_baseline:
        groups.insert(1, "ct2_baseline")
    if args.with_normalizer:
        groups.append("whisper_normalizer")
    if args.with_hf_model:
        groups.append("hf_finetuned")

    if not args.verify_only:
        try:
            from huggingface_hub import hf_hub_download
        except ImportError:
            print("huggingface_hub is not installed; run this with eval_cs/.venv-eval/Scripts/python.exe",
                  file=sys.stderr)
            return 2

    bad = 0
    for g in groups:
        for hub_path, rel, sha, size in FILES[g]:
            local = ROOT / rel
            if is_ok(local, sha, size):
                print(f"ok        {rel}")
                continue
            if args.verify_only:
                print(f"MISSING   {rel}" if not local.exists() else f"MISMATCH  {rel}")
                bad += 1
                continue
            cached = Path(hf_hub_download(repo_id=args.repo_id, filename=hub_path, revision=args.revision,
                                          repo_type="model"))
            local.parent.mkdir(parents=True, exist_ok=True)
            tmp = local.with_name(local.name + ".part")
            shutil.copyfile(cached, tmp)
            if tmp.stat().st_size == size and sha256_file(tmp) == sha:
                tmp.replace(local)
                print(f"download  {rel}")
            else:
                tmp.unlink()
                print(f"BAD HASH  {hub_path} (not saved)", file=sys.stderr)
                bad += 1
    if bad:
        print(f"{bad} file(s) missing or failed verification", file=sys.stderr)
        return 1
    print("all files verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
