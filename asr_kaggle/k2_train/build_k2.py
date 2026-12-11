"""Build asr_kaggle/k2_train/asr-whisper-k2-train.ipynb and kernel-metadata.json.

K2 = baseline on validation, fine-tuning with early stopping, model selection on validation
macro WER, HF evaluation on test, CT2 int8 export (fine-tuned + original base.en).

Usage:
    python asr_kaggle/k2_train/build_k2.py --mode smoke   # CPU, no accelerator, tiny subsets
    python asr_kaggle/k2_train/build_k2.py --mode full    # GPU T4 (1 of 2 visible)

Code origin: friend's notebook 02 (with permission), vendored verbatim in asr_kaggle/_vendor;
deviations are explicit patch() calls below.
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from common import (
    EXPECTED_DOWNLOAD_CONFIG_HASH,
    MODEL_ID,
    MODEL_REVISION,
    Notebook,
    patch,
    vendor,
)

SLUG = "asr-whisper-k2-train"
K1_SLUG = "jevonjustin/asr-whisper-k1-data"
EXPECTED_MANIFEST_SHA256 = {
    "train": "caf3ca27b765e474c543a75b737b51a6800be96c943ed697506b1ccd0ed0018e",
    "validation": "54de2721441e719fc9a2a1839802b09c7797c6e89d9d9a5fcd57fe7fbbecfec9",
    "test": "0fdcacdb94374d23764ca426bcb91a219ae6a27a3aed0d49e25dcde2944ec529",
}


def build(mode):
    nb = Notebook()

    nb.md(f"""
# K2 — Fine-tuning Whisper base.en (FLEURS en_us + AMI ihm) — RUN_MODE=`{mode}`

Asal kode: notebook `02_ASR_Training_Evaluation.ipynb` milik teman (dipakai dengan izin).
Fungsi inti disalin verbatim; perubahan untuk Kaggle tertulis di setiap judul sel.

Input: output kernel K1 (`{K1_SLUG}`), tanpa unduh ulang data. Isi notebook:
baseline HF di validation, fine-tuning dengan early stopping (patience 1, maks 3 epoch),
pemilihan model dari validation macro WER, pembekuan model (`model_selection_frozen.json`)
**sebelum** test dibuka, HF verify 200 baris untuk gate CT2 (gate dihitung di K3),
evaluasi HF baseline + fine-tuned di test, ekspor CT2 int8 fine-tuned dan base.en asli.

Mode `smoke`: CPU tanpa accelerator, subset kecil (train 16/sumber, validation 4/sumber,
maks 2 epoch, verify 2/sumber); langkah "test" memakai subset **validation** sehingga test
tidak disentuh sama sekali. Mode `full`: GPU T4, satu GPU (`CUDA_VISIBLE_DEVICES=0`).
""")

    # ------------------------------------------------------------- install
    nb.md("## 1. Install dependensi (versi dipin sama dengan run lama; notebook 02 cell 1)")
    nb.code(r"""
# ruff: noqa  (notebook hasil build berisi kode teman verbatim; yang di-lint adalah build script)
%pip install -q "transformers==4.57.1" "accelerate==1.11.0" "huggingface-hub==0.36.0" "tokenizers==0.22.1" "safetensors>=0.4.3" "pyarrow==19.0.1" "soundfile==0.13.1" "jiwer==4.0.0" "scipy==1.16.3" "numpy==2.1.3" "faster-whisper==1.2.1" "ctranslate2==4.6.2"
""")

    # ------------------------------------------------------------- config
    nb.md(r"""
## 2. Konfigurasi, input K1, perangkat (pengganti notebook 02 cell 2)

Perubahan: tanpa Google Drive; `CUDA_VISIBLE_DEVICES=0` sebelum import torch (Kaggle T4 memberi
2 GPU; run lama memakai 1 GPU, batch efektif 32); `EARLY_STOPPING_PATIENCE` jadi parameter
(keputusan: 1); mode smoke boleh CPU dan memakai fp32.
""")
    nb.code(
        r"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'  # sebelum import torch: hanya 1 GPU terlihat
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['WANDB_DISABLED'] = 'true'
import json, platform, shutil, time
import importlib.metadata as metadata
from pathlib import Path
import torch
from packaging.version import Version

T0 = time.perf_counter()
TIMINGS = {}
def mark(name):
    TIMINGS[name] = round(time.perf_counter() - T0, 1)
    print(f'[t={TIMINGS[name]} s] {name}', flush=True)

RUN_MODE = '__RUN_MODE__'
assert RUN_MODE in ('smoke', 'full')
SMOKE = RUN_MODE == 'smoke'

REQUIRED_VERSIONS = {'transformers': '4.57.1', 'accelerate': '1.11.0', 'huggingface-hub': '0.36.0',
                     'tokenizers': '0.22.1', 'pyarrow': '19.0.1', 'soundfile': '0.13.1', 'jiwer': '4.0.0',
                     'scipy': '1.16.3', 'numpy': '2.1.3', 'faster-whisper': '1.2.1', 'ctranslate2': '4.6.2'}
FOUND_VERSIONS = {name: metadata.version(name) for name in REQUIRED_VERSIONS}
WRONG = {k: (FOUND_VERSIONS[k], v) for k, v in REQUIRED_VERSIONS.items() if FOUND_VERSIONS[k] != v}
assert not WRONG, f'Versi paket tidak sesuai pin: {WRONG}'
print('Versi paket OK:', FOUND_VERSIONS)

found_audits = sorted(Path('/kaggle/input').glob('**/datasets/audits/download_v1/download_audit.json'))
assert len(found_audits) == 1, f'Harus tepat satu output K1 di /kaggle/input, ditemukan: {found_audits}'
DATA_ROOT = found_audits[0].parents[3]
print('Input K1:', DATA_ROOT)

usable = []
for candidate in (Path('/kaggle/tmp'), Path('/tmp')):
    try:
        candidate.mkdir(parents=True, exist_ok=True)
        (candidate / '.k2_probe').write_text('x'); (candidate / '.k2_probe').unlink()
        usable.append(candidate)
    except OSError as error:
        print('Tidak bisa dipakai:', candidate, error)
LOCAL_ROOT = max(usable, key=lambda p: shutil.disk_usage(p).free) / 'asr_fleurs_ami_v1'
LOCAL_ROOT.mkdir(parents=True, exist_ok=True)

MODEL_ID = '__MODEL_ID__'
MODEL_REVISION = '__MODEL_REVISION__'
EXPECTED_DOWNLOAD_CONFIG_HASH = '__CONFIG_HASH__'
EXPECTED_MANIFEST_SHA256 = __MANIFEST_SHA__
SEED = 42
TRAIN_BATCH_SIZE, GRADIENT_ACCUMULATION = 4, 8
EVAL_BATCH_SIZE = 4
MAX_EPOCHS, LEARNING_RATE = (2 if SMOKE else 3), 1e-5
EARLY_STOPPING_PATIENCE = 1
GENERATION_BEAMS = 3
RECOVERY_SAVE_STEPS = 250
CT2_VERIFY_PER_SOURCE = 2 if SMOKE else 100
CT2_TIMESTAMP_TOLERANCE_S = 0.5
MAX_CT2_WER_DRIFT_PP = 1.0
CT2_CPU_THREADS = min(4, os.cpu_count() or 1)
RUN_DIR = Path('/kaggle/working/run')
REPORTS = RUN_DIR / 'reports'
CHECKPOINTS = RUN_DIR / 'checkpoints'
HF_MODEL_DIR = RUN_DIR / 'artifacts/hf_model'
CT2_MODEL_DIR = RUN_DIR / 'artifacts/ct2_model'
CT2_BASELINE_DIR = RUN_DIR / 'artifacts/ct2_baseline'
PREPARED_DIR = DATA_ROOT / 'datasets/manifests/prepared_v1'
for directory in (LOCAL_ROOT, RUN_DIR, REPORTS, CHECKPOINTS):
    directory.mkdir(parents=True, exist_ok=True)

if SMOKE:
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
else:
    if not torch.cuda.is_available():
        raise RuntimeError('Mode full wajib GPU. Push dengan --accelerator NvidiaTeslaT4.')
    DEVICE = 'cuda'
if torch.cuda.is_available() and torch.cuda.device_count() != 1:
    raise RuntimeError('Notebook ini disiapkan untuk satu GPU agar urutan evaluasi per sumber konsisten.')
if Version(torch.__version__.split('+')[0]) < Version('2.6'):
    raise RuntimeError('Gunakan PyTorch >= 2.6 untuk loading state optimizer resume.')
FP16 = DEVICE == 'cuda'
N_TRAIN_DEVICES = max(1, torch.cuda.device_count())
EFFECTIVE_BATCH = TRAIN_BATCH_SIZE * GRADIENT_ACCUMULATION * N_TRAIN_DEVICES
print('Device:', DEVICE, '| cuda device_count:', torch.cuda.device_count(), '| fp16:', FP16)
print('Effective batch:', TRAIN_BATCH_SIZE, 'x', GRADIENT_ACCUMULATION, 'x', N_TRAIN_DEVICES, '=', EFFECTIVE_BATCH)
assert EFFECTIVE_BATCH == 32, 'Batch efektif harus 32 seperti run lama.'

ENVIRONMENT = {'python': platform.python_version(), 'platform': platform.platform(),
               'run_mode': RUN_MODE, 'device': DEVICE,
               'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
               'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
               'cuda_device_count': torch.cuda.device_count(), 'cpu_count': os.cpu_count(),
               'torch': torch.__version__, 'cuda': torch.version.cuda,
               'effective_batch': EFFECTIVE_BATCH, 'fp16': FP16,
               'packages': {p: metadata.version(p) for p in ['transformers', 'accelerate', 'huggingface-hub',
                               'pyarrow', 'soundfile', 'numpy', 'scipy', 'jiwer', 'ctranslate2', 'faster-whisper',
                               'tokenizers']}}
print(json.dumps(ENVIRONMENT, indent=2))
mark('config')
""".replace("__RUN_MODE__", mode)
        .replace("__MODEL_ID__", MODEL_ID)
        .replace("__MODEL_REVISION__", MODEL_REVISION)
        .replace("__CONFIG_HASH__", EXPECTED_DOWNLOAD_CONFIG_HASH)
        .replace("__MANIFEST_SHA__", json.dumps(EXPECTED_MANIFEST_SHA256))
    )

    # ------------------------------------------------------------- friend's helpers
    nb.md("## 3. Helper data, audit, dan resume (notebook 02 cell 3, verbatim)")
    nb.code(vendor("nb02_c6.py.txt"))
    nb.md("## 4. Helper model dan evaluasi (notebook 02 cell 4, verbatim)")
    nb.code(vendor("nb02_c8.py.txt"))

    nb.md("## 5. Baca hasil K1 (notebook 02 cell 5; root = input K1)")
    nb.code(r"""
from IPython.display import display
download_audit, raw_records, shard_states, download_rejections = load_download(
    DATA_ROOT, EXPECTED_DOWNLOAD_CONFIG_HASH)
display(pd.DataFrame(download_audit['summary']))
print('Penolakan saat download:', len(download_rejections))
display(pd.DataFrame(download_rejections))
atomic_json(REPORTS / 'download_audit_copy.json', download_audit)
atomic_json(REPORTS / 'environment.json', ENVIRONMENT)
""")

    nb.md("## 6. Salin raw ke disk lokal; verifikasi SHA-256 (notebook 02 cell 6, verbatim)")
    nb.code(r"""
raw_gib = stage_raw(DATA_ROOT, LOCAL_ROOT, raw_records, shard_states)
store = RawStore(LOCAL_ROOT)
print(f'Raw lokal terverifikasi: {raw_gib:.2f} GiB. Tidak ada download HF ulang.')
mark('stage_raw')
""")

    nb.md("## 7. Processor dan aturan preprocessing (notebook 02 cell 7, verbatim)")
    nb.code(vendor("nb02_c14.py.txt"))

    nb.md(r"""
## 8. Manifest beku dari K1 (notebook 02 cell 8)

`preprocess` mendeteksi audit K1 berstatus complete dengan `preparation_key` yang sama, lalu
membaca manifest beku dan memverifikasi hash-nya (tidak memproses ulang). Perubahan: input K1
read-only, jadi `preparation_config.json` tidak ditulis ulang melainkan dicek sama.
""")
    nb.code(
        patch(
            vendor("nb02_c16.py.txt"),
            "atomic_json(PREPARED_DIR / 'preparation_config.json', PREPARATION_CONFIG)",
            "assert read_json(PREPARED_DIR / 'preparation_config.json') == PREPARATION_CONFIG  # K2: input read-only",
        )
        + "\n"
        + r"""
assert preprocessing_audit['manifest_sha256'] == EXPECTED_MANIFEST_SHA256, 'Manifest beku berbeda dari K1/run lama.'
print('manifest_sha256 sama dengan K1 dan run lama.')
"""
    )

    nb.md(r"""
## 9. Subset smoke (hanya mode smoke)

Subset deterministik (urut `sha256(seed|smoke|example_id)`), lalu diurut lagi seperti manifest
beku. Pada mode smoke `frozen['test']` dikosongkan agar test tidak tersentuh.
""")
    nb.code(r"""
FULL_COUNTS = {s: len(frozen[s]) for s in SPLITS}
def smoke_subset(rows, per_source):
    picked = []
    for source in SOURCES:
        candidates = [r for r in rows if r['source'] == source]
        candidates.sort(key=lambda r: hashlib.sha256(f"{SEED}|smoke|{r['example_id']}".encode()).hexdigest())
        picked.extend(candidates[:per_source])
    return sorted(picked, key=lambda r: (r['source'], r['example_id']))

if SMOKE:
    frozen = {'train': smoke_subset(frozen['train'], 16),
              'validation': smoke_subset(frozen['validation'], 4),
              'test': []}
print('Mode:', RUN_MODE, '| jumlah dipakai:', {s: len(frozen[s]) for s in SPLITS}, '| jumlah penuh:', FULL_COUNTS)
""")

    nb.md(r"""
## 10. Bekukan konfigurasi run (notebook 02 cell 9)

Perubahan: `early_stopping_patience` dari parameter (1); `precision` fp32 hanya di mode smoke CPU.
""")
    c18 = vendor("nb02_c18.py.txt")
    c18 = patch(c18, "'early_stopping_patience': 2,", "'early_stopping_patience': EARLY_STOPPING_PATIENCE,")
    c18 = patch(c18, "'precision': 'fp16',", "'precision': 'fp16' if FP16 else 'fp32',")
    nb.code(c18 + "\nprint('Effective batch:', EFFECTIVE_BATCH)")

    nb.md("## 11. Baseline pretrained pada validation (notebook 02 cell 10, verbatim)")
    nb.code(vendor("nb02_c21.py.txt") + "\nmark('baseline_validation')")

    nb.md(r"""
## 12. Fine-tuning; resume dan simpan model terbaik (notebook 02 cell 11)

Verbatim (termasuk `AMPRecoveryCallback`, preflight FP32, loss scale awal 256), kecuali:
`EarlyStoppingCallback(early_stopping_patience=EARLY_STOPPING_PATIENCE)` dan `fp16=FP16`
(True di GPU; False hanya di smoke CPU).
""")
    c23 = vendor("nb02_c23.py.txt")
    c23 = patch(c23, "early_stopping_patience=2", "early_stopping_patience=EARLY_STOPPING_PATIENCE")
    c23 = patch(c23, "fp16=True,", "fp16=FP16,")
    nb.code(c23 + "\nmark('training')")

    nb.md(r"""
## 13. Bekukan pilihan model sebelum test dibuka (tambahan K2)

- Bobot `hf_model` dibandingkan tensor per tensor dengan checkpoint terbaik (risiko R13: peringatan
  `missing keys ['proj_out.weight']` karena bobot terikat).
- Cek `proj_out` terikat ke `embed_tokens` setelah dimuat.
- Tulis `model_selection_frozen.json` (+ sha256-nya). Setelah ini model tidak boleh berubah.
""")
    nb.code(r"""
from safetensors.torch import load_file
completion = read_json(REPORTS / 'training_complete.json')
best_checkpoint = Path(completion['best_checkpoint'])
saved_state = load_file(str(HF_MODEL_DIR / 'model.safetensors'))
best_state = load_file(str(best_checkpoint / 'model.safetensors'))
assert set(saved_state) == set(best_state), (sorted(set(saved_state) ^ set(best_state))[:10])
mismatched = [k for k in saved_state if not torch.equal(saved_state[k], best_state[k])]
assert not mismatched, f'hf_model berbeda dari checkpoint terbaik: {mismatched[:10]}'
check_model = load_hf(HF_MODEL_DIR)
tied = check_model.proj_out.weight.data_ptr() == check_model.model.decoder.embed_tokens.weight.data_ptr()
assert tied, 'proj_out tidak terikat ke embed_tokens.'
N_TENSORS_COMPARED = len(saved_state)
del check_model, saved_state, best_state; clear_models()

trainer_log = read_json(REPORTS / 'trainer_log.json')
epoch_evals = [{k: v for k, v in row.items() if k.startswith('eval_') or k in ('epoch', 'step')}
               for row in trainer_log if 'eval_macro_wer' in row]
selection = {'run_fingerprint': RUN_FINGERPRINT, 'run_mode': RUN_MODE,
             'model_sha256': completion['model_sha256'],
             'best_checkpoint': best_checkpoint.name, 'best_macro_wer': completion['best_macro_wer'],
             'global_step': completion['global_step'], 'epoch': completion['epoch'],
             'early_stopping_patience': EARLY_STOPPING_PATIENCE, 'max_epochs': MAX_EPOCHS,
             'selection_metric': 'validation macro_wer (mean of FLEURS and AMI WER)',
             'epoch_evals': epoch_evals, 'n_tensors_compared': N_TENSORS_COMPARED,
             'hf_model_equals_best_checkpoint': True, 'proj_out_tied_to_embed_tokens': True,
             'test_opened_before_freeze': False}
atomic_json(REPORTS / 'model_selection_frozen.json', selection)
SELECTION_SHA256 = file_hash(REPORTS / 'model_selection_frozen.json')
print(json.dumps(selection, indent=2))
print('model_selection_frozen.json sha256:', SELECTION_SHA256)
mark('model_frozen')
""")

    nb.md("## 14. Ekspor model terbaik ke CT2 int8 (notebook 02 cell 12, verbatim)")
    nb.code(vendor("nb02_c25.py.txt") + "\nmark('ct2_export_finetuned')")

    nb.md(r"""
## 15. Ekspor base.en asli ke CT2 int8 (tambahan, untuk evaluasi laptop)

Model dimuat dengan `load_hf` yang sama (revision dipin), disimpan seperti model fine-tuned
(`save_pretrained` + processor + tokenizer fast), lalu dikonversi dengan converter, `copy_files`,
dan `quantization='int8'` yang sama persis. K3 tidak mengevaluasi model ini.
""")
    nb.code(r"""
baseline_identity = {'model_id': MODEL_ID, 'model_revision': MODEL_REVISION,
                     'quantization': 'int8', 'ctranslate2': metadata.version('ctranslate2')}
baseline_marker = CT2_BASELINE_DIR / 'export_complete.json'
if baseline_marker.exists():
    previous = read_json(baseline_marker)
    if previous['identity'] != baseline_identity or file_hash(CT2_BASELINE_DIR / 'model.bin') != previous['model_sha256']:
        raise ValueError('Model CT2 baseline tersimpan tidak cocok.')
    print('Ekspor CT2 baseline telah selesai; dipakai kembali.')
else:
    base_local = LOCAL_ROOT / 'baseline_hf_model'
    shutil.rmtree(base_local, ignore_errors=True)
    base_model = load_hf(MODEL_ID, revision=MODEL_REVISION)
    base_model.save_pretrained(str(base_local), safe_serialization=True)
    processor.save_pretrained(base_local)
    WhisperTokenizerFast.from_pretrained(base_local).save_pretrained(base_local)
    del base_model; clear_models()
    local_export = LOCAL_ROOT / 'ct2_baseline_export.partial'
    shutil.rmtree(local_export, ignore_errors=True)
    TransformersConverter(str(base_local), copy_files=['tokenizer.json', 'preprocessor_config.json']).convert(
                          str(local_export), quantization='int8')
    for name in ['model.bin', 'config.json', 'tokenizer.json', 'preprocessor_config.json']:
        if not (local_export / name).exists():
            raise IOError('File CT2 baseline tidak lengkap: ' + name)
    if CT2_BASELINE_DIR.exists():
        shutil.rmtree(CT2_BASELINE_DIR)
    shutil.copytree(local_export, CT2_BASELINE_DIR)
    if file_hash(CT2_BASELINE_DIR / 'model.bin') != file_hash(local_export / 'model.bin'):
        raise IOError('Salinan model CT2 baseline tidak valid.')
    atomic_json(baseline_marker, {'identity': {**baseline_identity,
                                               'hf_model_sha256': file_hash(base_local / 'model.safetensors')},
                                  'model_sha256': file_hash(CT2_BASELINE_DIR / 'model.bin')})
    baseline_identity = read_json(baseline_marker)['identity']
print('CT2 baseline:', CT2_BASELINE_DIR, sorted(p.name for p in CT2_BASELINE_DIR.iterdir()))
mark('ct2_export_baseline')
""")

    nb.md(r"""
## 16. HF verify di validation untuk gate CT2 (notebook 02 cell 13, bagian HF)

Prediksi HF fine-tuned (GPU fp16, sama dengan aslinya) pada 100 baris validation per sumber.
Bagian CT2 dan rumus gate dijalankan di K3 (CPU).
""")
    nb.code(r"""
verify_rows = fixed_verify_rows(frozen, CT2_VERIFY_PER_SOURCE, SEED)
atomic_jsonl(REPORTS / 'ct2_verify_selection.jsonl', verify_rows)
hf_verify_records, hf_verify_scores = hf_predictions(HF_MODEL_DIR, verify_rows, 'finetuned_hf_verify',
                                                    'validation', batch_size=EVAL_BATCH_SIZE)
display(pd.DataFrame(hf_verify_scores))
mark('hf_verify')
""")

    nb.md(r"""
## 17. Test: baseline HF dan fine-tuned HF (notebook 02 cell 14, bagian HF)

Test dibuka setelah `model_selection_frozen.json` ada (deviasi urutan R8 disetujui: gate CT2
dihitung di K3). Mode smoke memakai subset validation sebagai pengganti test.
""")
    nb.code(r"""
assert (REPORTS / 'model_selection_frozen.json').exists(), 'Model belum dibekukan; test tidak boleh dibuka.'
assert file_hash(REPORTS / 'model_selection_frozen.json') == SELECTION_SHA256
assert file_hash(HF_MODEL_DIR / 'model.safetensors') == read_json(REPORTS / 'model_selection_frozen.json')['model_sha256']
if SMOKE:
    TEST_ROWS, TEST_SPLIT = frozen['validation'], 'smoke_validation_as_test'
else:
    TEST_ROWS, TEST_SPLIT = frozen['test'], 'test'
baseline_test_records, baseline_test_scores = hf_predictions(MODEL_ID, TEST_ROWS, 'baseline_hf',
                        TEST_SPLIT, revision=MODEL_REVISION, batch_size=EVAL_BATCH_SIZE)
fine_test_records, fine_test_scores = hf_predictions(HF_MODEL_DIR, TEST_ROWS, 'finetuned_hf',
                                                     TEST_SPLIT, batch_size=EVAL_BATCH_SIZE)
hf_test_scores = baseline_test_scores + fine_test_scores
atomic_json(REPORTS / 'hf_test_metrics.json', hf_test_scores)
display(pd.DataFrame(hf_test_scores)[['model_label', 'source', 'n_evaluated', 'audio_hours', 'wer_percent',
                                      'cer_percent', 'substitutions', 'deletions', 'insertions', 'empty_outputs', 'rtf']])
mark('hf_test')
""")

    nb.md("## 18. Ringkasan K2")
    nb.code(r"""
mark('done')
n_files, n_bytes = 0, 0
for path in Path('/kaggle/working').rglob('*'):
    if path.is_file():
        n_files += 1
        n_bytes += path.stat().st_size
k2_summary = {'run_mode': RUN_MODE, 'run_fingerprint': RUN_FINGERPRINT, 'timings_s': TIMINGS,
              'effective_batch': EFFECTIVE_BATCH, 'device': DEVICE, 'fp16': FP16,
              'counts_used': {s: len(frozen[s]) for s in SPLITS}, 'counts_full': FULL_COUNTS,
              'test_split_label': TEST_SPLIT, 'model_selection_sha256': SELECTION_SHA256,
              'ct2_finetuned_sha256': file_hash(CT2_MODEL_DIR / 'model.bin'),
              'ct2_baseline_sha256': file_hash(CT2_BASELINE_DIR / 'model.bin'),
              'output_files': n_files, 'output_gib': n_bytes / 2**30, 'environment': ENVIRONMENT}
atomic_json(REPORTS / 'k2_summary.json', k2_summary)
print(json.dumps(k2_summary, indent=2))
""")

    nb.write(HERE / f"{SLUG}.ipynb")
    metadata = {
        "id": f"jevonjustin/{SLUG}",
        "title": SLUG,
        "code_file": f"{SLUG}.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": mode == "full",
        "enable_tpu": False,
        "enable_internet": True,
        "keywords": [],
        "dataset_sources": [],
        "kernel_sources": [K1_SLUG],
        "competition_sources": [],
        "model_sources": [],
        "docker_image": "",
        "machine_shape": "NvidiaTeslaT4" if mode == "full" else "None",
    }
    (HERE / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("mode:", mode, "| metadata:", metadata["machine_shape"], "gpu:", metadata["enable_gpu"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "full"], required=True)
    build(parser.parse_args().mode)
