"""Build asr_kaggle/k3_ct2_eval/asr-whisper-k3-ct2-eval.ipynb and kernel-metadata.json.

K3 = CT2 int8 evaluation on CPU (no accelerator): input verification of K1 and K2 outputs,
CT2 verify gate (200 validation rows), throughput check, CT2 on the full test set, final test
metrics table (baseline HF + fine-tuned HF from K2 + CT2 int8), quality decision, error analysis.

Usage:
    python asr_kaggle/k3_ct2_eval/build_k3.py

Code origin: friend's notebook 02 (with permission), vendored verbatim in asr_kaggle/_vendor;
deviations are explicit patch() calls below.
"""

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

SLUG = "asr-whisper-k3-ct2-eval"
K1_SLUG = "jevonjustin/asr-whisper-k1-data"
K2_SLUG = "jevonjustin/asr-whisper-k2-train"
K2_NOTEBOOK = HERE.parent / "k2_train" / "asr-whisper-k2-train.ipynb"
EXPECTED_MANIFEST_SHA256 = {
    "train": "caf3ca27b765e474c543a75b737b51a6800be96c943ed697506b1ccd0ed0018e",
    "validation": "54de2721441e719fc9a2a1839802b09c7797c6e89d9d9a5fcd57fe7fbbecfec9",
    "test": "0fdcacdb94374d23764ca426bcb91a219ae6a27a3aed0d49e25dcde2944ec529",
}
# Recorded in the K2 run (artifacts/asr/k2/run/reports/k2_summary.json, ct2_finetuned_sha256).
# Used only as an extra assert; the primary check reads export_complete.json / k2_summary.json.
EXPECTED_K2_CT2_SHA256 = "c0a25504f2a38f7c627ce914fd4053c47cb51f3b7466564daeb7082cf30ef319"

# Patch log: (cell, one-line reason). Printed at the end of the build.
PATCHES = []


def logged_patch(cell, text, old, new, reason):
    PATCHES.append((cell, reason))
    return patch(text, old, new)


def k2_pip_cell():
    """The pip cell of K2 must be reused byte for byte (same pins)."""
    notebook = json.loads(K2_NOTEBOOK.read_text(encoding="utf-8"))
    cells = [
        "".join(c["source"])
        for c in notebook["cells"]
        if c["cell_type"] == "code" and "%pip install" in "".join(c["source"])
    ]
    if len(cells) != 1:
        raise ValueError(f"expected exactly one pip cell in K2 notebook, found {len(cells)}")
    return cells[0]


def build():
    nb = Notebook()

    nb.md(f"""
# K3 — Evaluasi CT2 int8 di CPU (Whisper base.en fine-tuned; FLEURS en_us + AMI ihm)

Asal kode: notebook `02_ASR_Training_Evaluation.ipynb` milik teman (dipakai dengan izin).
Fungsi inti disalin verbatim; perubahan untuk Kaggle tertulis di setiap judul sel.

Input: output kernel K1 (`{K1_SLUG}`) dan K2 (`{K2_SLUG}`); tanpa unduh data atau model.
Tanpa accelerator (CPU). Isi notebook:
verifikasi input (hash K1 dan K2), CT2 verify 200 baris validation (tanpa timestamp +
diagnostic timestamp) dan rumus gate, **cek throughput** (estimasi waktu CT2 test; peringatan
jika > 10 jam, kernel tetap lanjut), CT2 int8 pada seluruh test (urutan `frozen['test']`, cache
tiap 32 audio), tabel metrik final (baseline HF + fine-tuned HF dari K2 + CT2 int8),
`quality_decision.json`, analisis error per kalimat, dan 10 sampel validation.
""")

    # ------------------------------------------------------------- install
    nb.md("## 1. Install dependensi (pin identik dengan K2; notebook 02 cell 1)")
    nb.code(k2_pip_cell())

    # ------------------------------------------------------------- config
    nb.md(r"""
## 2. Konfigurasi dan input K1/K2 (pengganti notebook 02 cell 2)

Perubahan: tanpa mount Colab; tanpa GPU (`CUDA_VISIBLE_DEVICES` kosong); input K1 dan K2 dideteksi
dengan `glob` di `/kaggle/input` dan harus tepat satu. Konstanta sama dengan K2 dan dicocokkan
dengan `run_config.json` K2 di sel verifikasi.
""")
    nb.code(
        r"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''  # K3: CPU saja
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['WANDB_DISABLED'] = 'true'
import json, platform, shutil, time
import importlib.metadata as metadata
from pathlib import Path
import torch
from IPython.display import display

T0 = time.perf_counter()
TIMINGS = {}
def mark(name):
    TIMINGS[name] = round(time.perf_counter() - T0, 1)
    print(f'[t={TIMINGS[name]} s] {name}', flush=True)

REQUIRED_VERSIONS = {'transformers': '4.57.1', 'accelerate': '1.11.0', 'huggingface-hub': '0.36.0',
                     'tokenizers': '0.22.1', 'pyarrow': '19.0.1', 'soundfile': '0.13.1', 'jiwer': '4.0.0',
                     'scipy': '1.16.3', 'numpy': '2.1.3', 'faster-whisper': '1.2.1', 'ctranslate2': '4.6.2'}
FOUND_VERSIONS = {name: metadata.version(name) for name in REQUIRED_VERSIONS}
WRONG = {k: (FOUND_VERSIONS[k], v) for k, v in REQUIRED_VERSIONS.items() if FOUND_VERSIONS[k] != v}
assert not WRONG, f'Versi paket tidak sesuai pin: {WRONG}'
print('Versi paket OK:', FOUND_VERSIONS)
assert not torch.cuda.is_available(), 'K3 harus berjalan tanpa GPU.'

found_audits = sorted(Path('/kaggle/input').glob('**/datasets/audits/download_v1/download_audit.json'))
assert len(found_audits) == 1, f'Harus tepat satu output K1 di /kaggle/input, ditemukan: {found_audits}'
DATA_ROOT = found_audits[0].parents[3]
print('Input K1:', DATA_ROOT)
found_k2 = sorted(Path('/kaggle/input').glob('**/run/reports/model_selection_frozen.json'))
assert len(found_k2) == 1, f'Harus tepat satu output K2 di /kaggle/input, ditemukan: {found_k2}'
K2_RUN = found_k2[0].parents[1]
print('Input K2:', K2_RUN)

usable = []
for candidate in (Path('/kaggle/tmp'), Path('/tmp')):
    try:
        candidate.mkdir(parents=True, exist_ok=True)
        (candidate / '.k3_probe').write_text('x'); (candidate / '.k3_probe').unlink()
        usable.append(candidate)
    except OSError as error:
        print('Tidak bisa dipakai:', candidate, error)
LOCAL_ROOT = max(usable, key=lambda p: shutil.disk_usage(p).free) / 'asr_fleurs_ami_v1'
LOCAL_ROOT.mkdir(parents=True, exist_ok=True)

MODEL_ID = '__MODEL_ID__'
MODEL_REVISION = '__MODEL_REVISION__'
EXPECTED_DOWNLOAD_CONFIG_HASH = '__CONFIG_HASH__'
EXPECTED_MANIFEST_SHA256 = __MANIFEST_SHA__
EXPECTED_K2_CT2_SHA256 = '__K2_CT2_SHA__'
SEED = 42
EVAL_BATCH_SIZE = 4
GENERATION_BEAMS = 3
CT2_VERIFY_PER_SOURCE = 100
CT2_TIMESTAMP_TOLERANCE_S = 0.5
MAX_CT2_WER_DRIFT_PP = 1.0
CT2_CPU_THREADS = min(4, os.cpu_count() or 1)
THROUGHPUT_WARN_S = 10 * 3600
DEVICE = 'cpu'
RECOVERY_SAVE_STEPS = 250  # hanya dirujuk oleh helper training verbatim (tidak dipakai di K3)
K2_REPORTS = K2_RUN / 'reports'
HF_MODEL_DIR = K2_RUN / 'artifacts/hf_model'      # tokenizer + normalizer (read-only)
CT2_MODEL_DIR = K2_RUN / 'artifacts/ct2_model'    # dibaca langsung dari input (read-only)
REPORTS = Path('/kaggle/working/reports')
PREPARED_DIR = DATA_ROOT / 'datasets/manifests/prepared_v1'
REPORTS.mkdir(parents=True, exist_ok=True)

ENVIRONMENT = {'python': platform.python_version(), 'platform': platform.platform(),
               'run_mode': 'k3_ct2_eval', 'device': DEVICE,
               'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
               'cpu_count': os.cpu_count(), 'ct2_cpu_threads': CT2_CPU_THREADS,
               'torch': torch.__version__,
               'packages': {p: metadata.version(p) for p in ['transformers', 'accelerate', 'huggingface-hub',
                               'pyarrow', 'soundfile', 'numpy', 'scipy', 'jiwer', 'ctranslate2', 'faster-whisper',
                               'tokenizers']}}
try:
    with open('/proc/cpuinfo', encoding='utf-8') as handle:
        ENVIRONMENT['cpu_model'] = next((l.split(':', 1)[1].strip() for l in handle if l.startswith('model name')), None)
except OSError:
    ENVIRONMENT['cpu_model'] = None
print(json.dumps(ENVIRONMENT, indent=2))
mark('config')
""".replace("__MODEL_ID__", MODEL_ID)
        .replace("__MODEL_REVISION__", MODEL_REVISION)
        .replace("__CONFIG_HASH__", EXPECTED_DOWNLOAD_CONFIG_HASH)
        .replace("__MANIFEST_SHA__", json.dumps(EXPECTED_MANIFEST_SHA256))
        .replace("__K2_CT2_SHA__", EXPECTED_K2_CT2_SHA256)
    )

    # ------------------------------------------------------------- friend's helpers
    nb.md("## 3. Helper data, audit, dan resume (notebook 02 cell 3, verbatim)")
    nb.code(vendor("nb02_c6.py.txt"))
    nb.md("## 4. Helper model dan evaluasi (notebook 02 cell 4, verbatim; `ct2_predictions` dipakai di K3)")
    nb.code(vendor("nb02_c8.py.txt"))

    nb.md("## 5. Baca hasil K1 (notebook 02 cell 5; root = input K1)")
    nb.code(r"""
download_audit, raw_records, shard_states, download_rejections = load_download(
    DATA_ROOT, EXPECTED_DOWNLOAD_CONFIG_HASH)
display(pd.DataFrame(download_audit['summary']))
print('Penolakan saat download:', len(download_rejections))
display(pd.DataFrame(download_rejections))
atomic_json(REPORTS / 'download_audit_copy.json', download_audit)
atomic_json(REPORTS / 'environment.json', ENVIRONMENT)
""")

    # ------------------------------------------------------------- processor / normalizer
    nb.md(r"""
## 6. Processor dan normalizer (notebook 02 cell 7)

Perubahan: processor dan tokenizer dimuat dari `hf_model/` hasil K2 (disimpan K2 dari model/tokenizer
`openai/whisper-base.en` revision dipin), bukan dari Hub, sehingga K3 tidak mengunduh apa pun.
`normalizer.json` ikut tersimpan di sana, jadi `EnglishTextNormalizer` sama dengan K2.
""")
    c14 = vendor("nb02_c14.py.txt")
    c14 = logged_patch(
        "6 (nb02 c14)",
        c14,
        "WhisperProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION)",
        "WhisperProcessor.from_pretrained(str(HF_MODEL_DIR), local_files_only=True)  # K3: tokenizer dari K2 hf_model",
        "processor/tokenizer dari hf_model K2 (lokal), bukan unduh dari Hub",
    )
    nb.code(
        c14
        + "\n"
        + r"""
assert (HF_MODEL_DIR / 'normalizer.json').exists(), 'hf_model K2 tanpa normalizer.json'
assert read_json(HF_MODEL_DIR / 'normalizer.json') == processor.tokenizer.english_spelling_normalizer
assert len(processor.tokenizer.english_spelling_normalizer) > 100
"""
    )

    # ------------------------------------------------------------- frozen manifest
    nb.md(r"""
## 7. Manifest beku dari K1 (notebook 02 cell 8)

Sama dengan K2: `preprocess` mendeteksi audit K1 berstatus complete dengan `preparation_key` yang
sama, membaca manifest beku, dan memverifikasi hash-nya (tidak memproses ulang). Perubahan: input K1
read-only, jadi `preparation_config.json` tidak ditulis ulang melainkan dicek sama.
""")
    c16 = logged_patch(
        "7 (nb02 c16)",
        vendor("nb02_c16.py.txt"),
        "atomic_json(PREPARED_DIR / 'preparation_config.json', PREPARATION_CONFIG)",
        "assert read_json(PREPARED_DIR / 'preparation_config.json') == PREPARATION_CONFIG  # K3: input read-only",
        "input K1 read-only: cek preparation_config.json sama, bukan tulis ulang (sama dengan K2)",
    )
    nb.code(
        "store = RawStore(LOCAL_ROOT)  # K3: lazy; shard yang dibutuhkan disalin+diverifikasi di sel 9\n"
        + c16
        + "\n"
        + r"""
assert preprocessing_audit['manifest_sha256'] == EXPECTED_MANIFEST_SHA256, 'Manifest beku berbeda dari K1/run lama.'
assert preprocessing_audit['preparation_key'] == PREPARATION_KEY
print('manifest_sha256 sama dengan K1 dan run lama.')
mark('frozen_manifest')
"""
    )

    # ------------------------------------------------------------- K2 verification
    nb.md(r"""
## 8. Verifikasi input K2 sebelum evaluasi apa pun (tambahan K3)

- `DECODE_CONFIG` disalin verbatim dari bagian awal notebook 02 cell 9; seluruh konstanta K3 harus
  sama dengan `run_config.json` K2.
- `run_fingerprint` sama di `run_config.json`, `training_complete.json`, `model_selection_frozen.json`,
  `k2_summary.json`, dan `export_complete.json`; `test_opened_before_freeze` harus `false`.
- sha256 `ct2_model/model.bin` = `export_complete.json` = `k2_summary.json`; sha256
  `model_selection_frozen.json` = yang dicatat K2.
- Audit K1 = salinan di K2; versi paket sama dengan K2.
""")
    c18 = vendor("nb02_c18.py.txt")
    decode_cell = c18[: c18.index("TRAIN_CONFIG = ")]
    assert decode_cell.startswith("DECODE_CONFIG = ") and "RUN_FINGERPRINT" not in decode_cell
    PATCHES.append(("8 (nb02 c18)", "hanya bagian DECODE_CONFIG yang dipakai (TRAIN_CONFIG/RUN_FINGERPRINT dibaca dari K2 karena versi torch K3 berbeda)"))
    nb.code(
        decode_cell.rstrip("\n")
        + "\n"
        + r"""
run_config = read_json(K2_RUN / 'run_config.json')
training_complete = read_json(K2_REPORTS / 'training_complete.json')
selection = read_json(K2_REPORTS / 'model_selection_frozen.json')
k2_summary = read_json(K2_REPORTS / 'k2_summary.json')
ct2_export = read_json(CT2_MODEL_DIR / 'export_complete.json')
cfg = run_config['config']

RUN_FINGERPRINT = run_config['run_fingerprint']
assert RUN_FINGERPRINT == training_complete['run_fingerprint'] == selection['run_fingerprint'] \
    == k2_summary['run_fingerprint'] == ct2_export['identity']['run_fingerprint'], 'run_fingerprint K2 tidak konsisten'
assert selection['test_opened_before_freeze'] is False
assert cfg['run_mode'] == selection['run_mode'] == k2_summary['run_mode'] == 'full'
assert k2_summary['test_split_label'] == 'test' and k2_summary['counts_used'] == k2_summary['counts_full']
assert k2_summary['counts_used'] == {s: len(frozen[s]) for s in SPLITS}, 'Jumlah data K2 berbeda dari manifest beku.'

# Konstanta K3 == konfigurasi K2.
assert cfg['model_id'] == MODEL_ID and cfg['model_revision'] == MODEL_REVISION
assert cfg['seed'] == SEED and cfg['eval_batch_size'] == EVAL_BATCH_SIZE
assert cfg['preparation_key'] == PREPARATION_KEY
assert cfg['manifest_sha256'] == EXPECTED_MANIFEST_SHA256 == preprocessing_audit['manifest_sha256']
assert cfg['decode'] == DECODE_CONFIG and DECODE_CONFIG['beam_size'] == GENERATION_BEAMS
assert cfg['ct2_verify_per_source'] == CT2_VERIFY_PER_SOURCE
assert cfg['ct2_timestamp_tolerance_s'] == CT2_TIMESTAMP_TOLERANCE_S
assert cfg['max_ct2_wer_drift_pp'] == MAX_CT2_WER_DRIFT_PP
assert cfg['ctranslate2'] == FOUND_VERSIONS['ctranslate2'] and cfg['faster_whisper'] == FOUND_VERSIONS['faster-whisper']
assert cfg['transformers'] == FOUND_VERSIONS['transformers']

# Hash model dan pembekuan.
for name in ['model.bin', 'config.json', 'tokenizer.json', 'preprocessor_config.json']:
    assert (CT2_MODEL_DIR / name).is_file(), 'File CT2 hilang: ' + name
CT2_MODEL_SHA256 = file_hash(CT2_MODEL_DIR / 'model.bin')
assert CT2_MODEL_SHA256 == ct2_export['model_sha256'] == k2_summary['ct2_finetuned_sha256'], 'model.bin CT2 berubah'
assert CT2_MODEL_SHA256 == EXPECTED_K2_CT2_SHA256  # tambahan: nilai tercatat di k2_summary lokal
assert ct2_export['identity']['quantization'] == 'int8'
assert ct2_export['identity']['ctranslate2'] == FOUND_VERSIONS['ctranslate2']
assert ct2_export['identity']['hf_model_sha256'] == selection['model_sha256'] == training_complete['model_sha256']
SELECTION_SHA256 = file_hash(K2_REPORTS / 'model_selection_frozen.json')
assert SELECTION_SHA256 == k2_summary['model_selection_sha256'], 'model_selection_frozen.json berubah setelah K2'
if (HF_MODEL_DIR / 'model.safetensors').exists():
    assert file_hash(HF_MODEL_DIR / 'model.safetensors') == selection['model_sha256']

# Data/lingkungan K2 == K1/K3.
assert read_json(K2_REPORTS / 'download_audit_copy.json') == download_audit
assert read_json(K2_REPORTS / 'preprocessing_audit.json') == preprocessing_audit
assert read_json(K2_REPORTS / 'environment.json')['packages'] == ENVIRONMENT['packages'], 'Versi paket K2 berbeda'
print('Verifikasi input K1/K2 OK. run_fingerprint:', RUN_FINGERPRINT)
print('ct2 model.bin sha256:', CT2_MODEL_SHA256, '| model_selection sha256:', SELECTION_SHA256)
mark('verify_k2_inputs')
"""
    )

    nb.md(r"""
## 9. Baris verify dan prediksi HF dari K2 (notebook 02 cell 13/14, bagian HF)

K2 yang menjalankan HF di GPU (fp16, sama dengan aslinya). K3 memuat prediksinya dan memverifikasi
dengan `verify_prediction_cache` (identitas model, fingerprint, decode, urutan ID, reference) lalu
menghitung ulang skor dengan `score_records` dan mencocokkannya dengan metrik yang disimpan K2.
200 baris verify harus sama dengan `fixed_verify_rows` dari manifest beku.
""")
    nb.code(r"""
k2_verify_rows = read_jsonl(K2_REPORTS / 'ct2_verify_selection.jsonl')
recomputed_verify_rows = fixed_verify_rows(frozen, CT2_VERIFY_PER_SOURCE, SEED)
assert len(k2_verify_rows) == 2 * CT2_VERIFY_PER_SOURCE
assert k2_verify_rows == recomputed_verify_rows, 'Baris verify K2 berbeda dari fixed_verify_rows(manifest beku).'

K2_HF_MODEL_PATH = '/kaggle/working/run/artifacts/hf_model'  # string path yang tercatat di identitas cache K2

def assert_scores_match(label, new, saved):
    if len(new) != len(saved):
        raise ValueError(label + ': jumlah baris skor berbeda')
    for a, b in zip(new, saved):
        if a.keys() != b.keys():
            raise ValueError(label + ': kolom skor berbeda')
        for key in a:
            x, y = a[key], b[key]
            same = (x == y) if (x is None or y is None or isinstance(x, (str, int))) \
                else math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-9)
            if not same:
                raise ValueError(f'{label}: skor {key} berbeda ({x!r} vs {y!r}) pada {a["source"]}')

def load_k2_hf(label, split, rows, identity):
    path = K2_REPORTS / (label + '_' + split + '_predictions.jsonl')
    meta_path = path.with_suffix('.meta.json')
    assert path.exists() and meta_path.exists(), 'Prediksi/meta K2 tidak ada: ' + path.name
    assert read_json(meta_path)['identity'] == identity, 'Identitas cache K2 berbeda: ' + path.name
    records = verify_prediction_cache(path, rows, identity)
    by_id = {r['example_id']: r for r in records}
    if len(by_id) != len(rows):
        raise ValueError('Coverage prediksi HF K2 tidak lengkap: ' + path.name)
    records = [by_id[r['example_id']] for r in rows]
    scores = score_records(records, normalizer, label, split)
    assert_scores_match(label, scores, read_json(K2_REPORTS / (label + '_' + split + '_metrics.json')))
    return records, scores

fine_identity = {'model': K2_HF_MODEL_PATH, 'revision': None, 'run_fingerprint': RUN_FINGERPRINT,
                 'decoder': DECODE_CONFIG, 'model_sha256': selection['model_sha256']}
base_identity = {'model': MODEL_ID, 'revision': MODEL_REVISION, 'run_fingerprint': RUN_FINGERPRINT,
                 'decoder': DECODE_CONFIG}
k2_hf_verify_records, k2_hf_verify_scores = load_k2_hf('finetuned_hf_verify', 'validation',
                                                       k2_verify_rows, fine_identity)
k2_baseline_test_records, k2_baseline_test_scores = load_k2_hf('baseline_hf', 'test',
                                                               frozen['test'], base_identity)
k2_fine_test_records, k2_fine_test_scores = load_k2_hf('finetuned_hf', 'test',
                                                       frozen['test'], fine_identity)
print('Prediksi HF K2 terverifikasi:', len(k2_hf_verify_records), 'verify,',
      len(k2_baseline_test_records), 'baseline test,', len(k2_fine_test_records), 'fine-tuned test')
display(pd.DataFrame(k2_hf_verify_scores + k2_baseline_test_scores + k2_fine_test_scores)[
    ['model_label', 'split', 'source', 'n_evaluated', 'wer_percent', 'cer_percent']])
mark('verify_k2_predictions')
""")

    nb.md(r"""
## 10. Verifikasi sha256 shard audio yang dibutuhkan (notebook 02 cell 6)

Sama dengan K2 (`stage_raw` verbatim), tetapi hanya untuk shard yang dipakai K3 (test dan baris
verify validation), bukan seluruh dataset. Hash shard dibandingkan dengan state job K1.
""")
    PATCHES.append(("10 (nb02 c12)", "stage_raw hanya untuk record test + verify (K3 tidak memakai train/validation lain); fungsi tidak diubah"))
    nb.code(r"""
needed_rows = [*frozen['test'], *k2_verify_rows]
raw_gib = stage_raw(DATA_ROOT, LOCAL_ROOT, needed_rows, shard_states)
print(f'Raw lokal terverifikasi (hanya shard K3): {raw_gib:.2f} GiB.')
mark('stage_raw')
""")

    # ------------------------------------------------------------- CT2 verify + gate
    nb.md(r"""
## 11. Gate CT2 (notebook 02 cell 13, bagian CT2) + cek throughput (tambahan K3)

HF verify dari K2 (sel 9). CT2 verify tanpa timestamp lalu diagnostic timestamp, rumus gate tidak
diubah (ambang drift 1.0 pp, toleransi 0.5 s). **Cek throughput**: segera setelah CT2 verify tanpa
timestamp dihitung estimasi waktu CT2 test; jika > 10 jam dicetak peringatan, kernel tetap lanjut.
""")
    c28 = vendor("nb02_c28.py.txt")
    c28 = logged_patch(
        "11 (nb02 c28)",
        c28,
        "hf_verify_records, hf_verify_scores = hf_predictions(HF_MODEL_DIR, verify_rows, 'finetuned_hf_verify',\n"
        "                                                    'validation', batch_size=EVAL_BATCH_SIZE)\n",
        "assert verify_rows == k2_verify_rows  # K3: baris sama dengan yang dipakai K2\n"
        "hf_verify_records, hf_verify_scores = k2_hf_verify_records, k2_hf_verify_scores  # K3: HF verify GPU dari K2\n",
        "HF verify tidak dijalankan ulang (butuh GPU fp16); prediksi K2 yang terverifikasi dipakai",
    )
    throughput = r"""
ct2_verify_wall_s = time.perf_counter() - ct2_verify_start
verify_infer_s = sum(r['inference_s'] for r in ct2_verify_records)
verify_audio_s = sum(r['duration_s'] for r in ct2_verify_records)
test_audio_s = sum(r['duration_s'] for r in frozen['test'])
n_test_rows = len(frozen['test'])
est_by_audio_s = verify_infer_s / verify_audio_s * test_audio_s
est_by_row_s = verify_infer_s / len(ct2_verify_records) * n_test_rows
per_source_estimate = {}
for _source in SOURCES:
    _vr = [r for r in ct2_verify_records if r['source'] == _source]
    _ta = sum(r['duration_s'] for r in frozen['test'] if r['source'] == _source)
    _ratio = sum(r['inference_s'] for r in _vr) / sum(r['duration_s'] for r in _vr)
    per_source_estimate[_source] = {'verify_inference_s': sum(r['inference_s'] for r in _vr),
                                    'verify_audio_s': sum(r['duration_s'] for r in _vr),
                                    'inference_s_per_audio_s': _ratio, 'test_audio_s': _ta,
                                    'estimate_test_s': _ratio * _ta}
k3_throughput = {'basis': 'CT2 int8 CPU, verify 200 baris validation, tanpa timestamp (inference_s per baris, tanpa warm-up/load)',
                 'n_verify_rows': len(ct2_verify_records), 'verify_inference_s': verify_infer_s,
                 'verify_wall_s_including_warmup_and_load': ct2_verify_wall_s, 'verify_audio_s': verify_audio_s,
                 'inference_s_per_audio_s': verify_infer_s / verify_audio_s,
                 'test_n_rows': n_test_rows, 'test_audio_s': test_audio_s,
                 'estimate_test_s_by_audio': est_by_audio_s, 'estimate_test_hours_by_audio': est_by_audio_s / 3600,
                 'estimate_test_s_by_row': est_by_row_s, 'estimate_test_hours_by_row': est_by_row_s / 3600,
                 'per_source_estimate': per_source_estimate,
                 'estimate_test_s_per_source_sum': sum(v['estimate_test_s'] for v in per_source_estimate.values()),
                 'threshold_s': THROUGHPUT_WARN_S, 'exceeds_threshold': est_by_audio_s > THROUGHPUT_WARN_S,
                 'ct2_cpu_threads': CT2_CPU_THREADS, 'cpu_model': ENVIRONMENT.get('cpu_model'),
                 'note': 'Estimasi kasar; kernel tidak berhenti atau membagi test otomatis.'}
atomic_json(REPORTS / 'k3_throughput.json', k3_throughput)
print(json.dumps(k3_throughput, indent=2))
print(f'Estimasi waktu CT2 test: {est_by_audio_s:.0f} s = {est_by_audio_s / 3600:.2f} jam (per detik audio); '
      f'{est_by_row_s:.0f} s = {est_by_row_s / 3600:.2f} jam (per baris x {n_test_rows}).')
if est_by_audio_s > THROUGHPUT_WARN_S:
    print('!' * 100)
    print(f'!!! PERINGATAN K3: estimasi waktu CT2 test = {est_by_audio_s / 3600:.2f} jam > 10 jam; '
          'pertimbangkan cadangan K3-b (asr-whisper-k3-ct2-eval-b). Kernel TETAP lanjut. !!!')
    print('!' * 100)
mark('throughput_check')
"""
    c28 = logged_patch(
        "11 (nb02 c28)",
        c28,
        "ct2_verify_records, ct2_verify_scores = ct2_predictions(verify_rows, 'finetuned_ct2_verify', 'validation')\n",
        "ct2_verify_start = time.perf_counter()\n"
        "ct2_verify_records, ct2_verify_scores = ct2_predictions(verify_rows, 'finetuned_ct2_verify', 'validation')\n"
        + throughput.strip("\n")
        + "\n",
        "tambah cek throughput (estimasi waktu CT2 test, peringatan > 10 jam) tepat setelah CT2 verify tanpa timestamp",
    )
    nb.code(c28 + "\nmark('ct2_verify_gate')")

    # ------------------------------------------------------------- CT2 test
    nb.md(r"""
## 12. Test: tabel metrik final (notebook 02 cell 14/30)

Baseline HF dan fine-tuned HF dari K2 (sudah diverifikasi di sel 9); CT2 int8 dijalankan di sini pada
seluruh `frozen['test']` (cache prediksi tiap 32 audio). Urutan dan kolom tabel sama dengan aslinya.
""")
    c30 = vendor("nb02_c30.py.txt")
    c30 = logged_patch(
        "12 (nb02 c30)",
        c30,
        "baseline_test_records, baseline_test_scores = hf_predictions(MODEL_ID, frozen['test'], 'baseline_hf',\n"
        "                        'test', revision=MODEL_REVISION, batch_size=EVAL_BATCH_SIZE)\n"
        "fine_test_records, fine_test_scores = hf_predictions(HF_MODEL_DIR, frozen['test'], 'finetuned_hf',\n"
        "                                                     'test', batch_size=EVAL_BATCH_SIZE)\n",
        "baseline_test_records, baseline_test_scores = k2_baseline_test_records, k2_baseline_test_scores  # K3: dari K2\n"
        "fine_test_records, fine_test_scores = k2_fine_test_records, k2_fine_test_scores  # K3: dari K2\n",
        "HF test (baseline dan fine-tuned) dijalankan di K2 GPU; prediksinya dimuat dan diverifikasi",
    )
    c30 = logged_patch(
        "12 (nb02 c30)",
        c30,
        "print('RTF HF: batch GPU. RTF CT2: CPU Colab. Keduanya bukan benchmark laptop target.')",
        "print('RTF HF: batch GPU Kaggle T4 (K2). RTF CT2: CPU Kaggle (K3). Keduanya bukan benchmark laptop target.')",
        "teks catatan RTF: Kaggle, bukan Colab",
    )
    nb.code(c30 + "\nmark('ct2_test')")

    # ------------------------------------------------------------- c32
    nb.md("## 13. Keputusan kualitas dan analisis error (notebook 02 cell 16/32, verbatim)")
    nb.code(vendor("nb02_c32.py.txt") + "\nmark('quality_decision')")

    # ------------------------------------------------------------- c34 samples
    nb.md(r"""
## 14. Sampel validation untuk laptop (bagian notebook 02 cell 34)

Hanya 5 sampel per sumber (WAV float 16 kHz + `references.json`) dari baris verify, kode dari
cell 34 tanpa paket server/ZIP. `ct2_model/` tidak disalin ulang; model ada di output K2.
""")
    PATCHES.append(("14 (nb02 c34)", "hanya potongan penyimpanan validation_samples; tanpa paket/ZIP/server; target REPORTS/validation_samples"))
    nb.code(r"""
samples_dir = REPORTS / 'validation_samples'; samples_dir.mkdir(exist_ok=True)
sample_rows = []
for source in SOURCES:
    for i, row in enumerate([r for r in verify_rows if r['source'] == source][:5]):
        name = source + '_' + str(i) + '.wav'
        sf.write(samples_dir / name, store.waveform(row), 16000, subtype='FLOAT')
        sample_rows.append({'file': name, 'example_id': row['example_id'], 'reference': row['text_original']})
atomic_json(samples_dir / 'references.json', sample_rows)
print('Sampel validation:', len(sample_rows))
mark('validation_samples')
""")

    # ------------------------------------------------------------- summary
    nb.md("## 15. Ringkasan K3")
    nb.code(r"""
mark('done')
input_sha256 = {
    'k1_manifest_sha256': EXPECTED_MANIFEST_SHA256, 'k1_config_hash': EXPECTED_DOWNLOAD_CONFIG_HASH,
    'k1_preparation_key': PREPARATION_KEY,
    'k2_ct2_model_bin': CT2_MODEL_SHA256, 'k2_hf_model_safetensors': selection['model_sha256'],
    'k2_model_selection_frozen': SELECTION_SHA256,
    'k2_run_config': file_hash(K2_RUN / 'run_config.json'),
    'k2_training_complete': file_hash(K2_REPORTS / 'training_complete.json'),
    'k2_k2_summary': file_hash(K2_REPORTS / 'k2_summary.json'),
    'k2_ct2_export_complete': file_hash(CT2_MODEL_DIR / 'export_complete.json'),
    'k2_ct2_verify_selection': file_hash(K2_REPORTS / 'ct2_verify_selection.jsonl'),
    **{'k2_' + name: file_hash(K2_REPORTS / name) for name in [
        'finetuned_hf_verify_validation_predictions.jsonl', 'baseline_hf_test_predictions.jsonl',
        'finetuned_hf_test_predictions.jsonl']}}
output_files = []
for path in sorted(Path('/kaggle/working').rglob('*')):
    if path.is_file():
        output_files.append({'path': str(path.relative_to('/kaggle/working')), 'bytes': path.stat().st_size})
k3_summary = {'run_fingerprint': RUN_FINGERPRINT, 'timings_s': TIMINGS,
              'ct2_gate': ct2_gate, 'throughput': {k: k3_throughput[k] for k in (
                  'estimate_test_s_by_audio', 'estimate_test_s_by_row', 'exceeds_threshold')},
              'ct2_test_inference_s': next(s['inference_s'] for s in ct2_test_scores if s['source'] == 'combined'),
              'quality_decision': quality_decision, 'input_sha256': input_sha256,
              'environment': ENVIRONMENT,
              'output_files_before_summary': output_files,
              'output_bytes_before_summary': sum(f['bytes'] for f in output_files)}
atomic_json(REPORTS / 'k3_summary.json', k3_summary)
print(json.dumps(k3_summary, indent=2))
""")

    nb.write(HERE / f"{SLUG}.ipynb")
    metadata_json = {
        "id": f"jevonjustin/{SLUG}",
        "title": SLUG,
        "code_file": f"{SLUG}.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": True,
        "keywords": [],
        "dataset_sources": [],
        "kernel_sources": [K1_SLUG, K2_SLUG],
        "competition_sources": [],
        "model_sources": [],
        "docker_image": "",
        "machine_shape": "None",
    }
    (HERE / "kernel-metadata.json").write_text(
        json.dumps(metadata_json, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print("metadata:", metadata_json["machine_shape"], "gpu:", metadata_json["enable_gpu"])
    print("patch() deviations:")
    for cell, reason in PATCHES:
        print(f"  - [{cell}] {reason}")


if __name__ == "__main__":
    build()
