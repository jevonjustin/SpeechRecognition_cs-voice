"""Build asr_kaggle/k1_data/asr-whisper-k1-data.ipynb (K1: download + select + preprocess + freeze).

Runs on Kaggle CPU with internet. Code origin: friend's notebooks 01 and 02 (with permission),
vendored verbatim in asr_kaggle/_vendor; deviations are explicit patch() calls below.
"""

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

nb = Notebook()

nb.md(r"""
# K1 — Data ASR: FLEURS en_us + AMI ihm (unduh, pilih, preprocessing, freeze)

Notebook Kaggle **CPU + internet**. Tidak memakai kuota GPU.

Asal kode: notebook `01_Download_Dataset.ipynb` dan `02_ASR_Training_Evaluation.ipynb` milik teman
(dipakai dengan izin). Fungsi inti disalin verbatim; perubahan untuk Kaggle hanya:
path (Drive → `/kaggle/working`), index metadata disimpan di disk sementara (bukan output),
preview audio tanpa widget, dan preprocessing (notebook 02 cell 7-8) dijalankan di sini agar
manifest beku langsung menjadi output K1.

Yang dipertahankan persis: revision dataset, logika pemilihan AMI train (seed 42, target 20 jam,
maks 30 detik, bergiliran per meeting/speaker), split resmi, aturan preprocessing dan filter.

Output (`/kaggle/working/asr_data`, layout relatif sama dengan run lama):
`datasets/raw/...` (Parquet audio asli), `datasets/manifests/download_v1/...`,
`datasets/audits/download_v1/...`, `datasets/manifests/prepared_v1/...`, `reports_k1/...`.
""")

# ------------------------------------------------------------------ install
nb.md("## 1. Install dependensi (versi dipin sama dengan run lama)")
nb.code(r"""
# ruff: noqa  (notebook hasil build berisi kode teman verbatim; yang di-lint adalah build script)
%pip install -q "huggingface_hub==0.36.0" "pyarrow==19.0.1" "soundfile==0.13.1" "pandas>=2.2,<3" "tqdm>=4.66,<5" "transformers==4.57.1" "tokenizers==0.22.1" "scipy==1.16.3" "numpy==2.1.3"
""")

# ------------------------------------------------------------------ config
nb.md("## 2. Konfigurasi, path Kaggle, cek versi paket")
nb.code(r"""
import os, sys, time, json, shutil, platform
import importlib.metadata as package_metadata
from pathlib import Path

T0 = time.perf_counter()
TIMINGS = {}
def mark(name):
    TIMINGS[name] = round(time.perf_counter() - T0, 1)
    print(f"[t={TIMINGS[name]} s] {name}", flush=True)

os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_ETAG_TIMEOUT"] = "30"
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

REQUIRED_VERSIONS = {"huggingface-hub": "0.36.0", "pyarrow": "19.0.1", "soundfile": "0.13.1",
                     "transformers": "4.57.1", "tokenizers": "0.22.1", "scipy": "1.16.3", "numpy": "2.1.3"}
FOUND_VERSIONS = {name: package_metadata.version(name) for name in REQUIRED_VERSIONS}
WRONG = {k: (FOUND_VERSIONS[k], v) for k, v in REQUIRED_VERSIONS.items() if FOUND_VERSIONS[k] != v}
assert not WRONG, f"Versi paket tidak sesuai pin: {WRONG}"
print("Versi paket OK:", FOUND_VERSIONS)

PROJECT_ROOT = Path("/kaggle/working/asr_data")
PROJECT_ROOT.mkdir(parents=True, exist_ok=True)

def free_gib(path):
    return shutil.disk_usage(path).free / 2**30

usable = []
for candidate in (Path("/kaggle/tmp"), Path("/tmp")):
    try:
        candidate.mkdir(parents=True, exist_ok=True)
        probe = candidate / ".k1_probe"
        probe.write_text("x")
        probe.unlink()
        usable.append(candidate)
    except OSError as error:
        print("Tidak bisa dipakai:", candidate, error)
assert usable, "Tidak ada direktori sementara yang bisa ditulis."
for candidate in usable + [Path("/kaggle/working")]:
    usage = shutil.disk_usage(candidate)
    print(f"{candidate}: total {usage.total/2**30:.1f} GiB, bebas {usage.free/2**30:.1f} GiB, dev {os.stat(candidate).st_dev}")
LOCAL_BASE = max(usable, key=free_gib)
LOCAL_ROOT = LOCAL_BASE / "asr_work/download_v1"
LOCAL_ROOT.mkdir(parents=True, exist_ok=True)

AMI_TRAIN_HOURS = 20.0
SEED = 42
EXPECTED_DOWNLOAD_CONFIG_HASH = "__EXPECTED_DOWNLOAD_CONFIG_HASH__"
print("Output:", PROJECT_ROOT)
print("Cache sementara:", LOCAL_ROOT)
print("Target train AMI:", AMI_TRAIN_HOURS, "jam | seed", SEED)
print("CPU:", os.cpu_count(), "| Python:", platform.python_version())
mark("config")
""".replace("__EXPECTED_DOWNLOAD_CONFIG_HASH__", EXPECTED_DOWNLOAD_CONFIG_HASH))

# ------------------------------------------------------------------ friend's nb01 helpers
nb.md(r"""
## 3. Fungsi download, pemilihan, ingest, audit (notebook 01 cell 3, verbatim)

Satu-satunya perubahan: index metadata per file sumber disimpan di disk sementara
(`LOCAL_ROOT/index`), bukan di output, untuk mengurangi jumlah file output. Index tidak
mempengaruhi `config_hash`, pemilihan, maupun manifest.
""")
nb01_c6 = vendor("nb01_c6.py.txt")
nb01_c6 = patch(
    nb01_c6,
    '"index": root / "datasets/manifests/download_v1/index",',
    '"index": local / "index",  # K1 Kaggle: index di disk sementara, bukan output',
)
nb.code(nb01_c6)

# ------------------------------------------------------------------ catalog + disk gate
nb.md("## 4. Sumber, revision, `config_hash`, dan gate ruang disk")
nb.code(r"""
from IPython.display import display

CTX = make_context(PROJECT_ROOT, LOCAL_ROOT, AMI_TRAIN_HOURS, SEED)
print("config_hash:", CTX["config_hash"])
assert CTX["config_hash"] == EXPECTED_DOWNLOAD_CONFIG_HASH, "config_hash berbeda dari run lama; berhenti."

CATALOG = source_catalog(CTX)
catalog_table = pd.DataFrame(CATALOG)
display(catalog_table.groupby(["source", "split"]).agg(
    source_files=("hf_file", "count"), source_bytes=("size_bytes", "sum")
).assign(source_gib=lambda x: x.source_bytes / 2**30))

source_gib = catalog_table.size_bytes.sum() / 2**30
SELECTED_GIB_RUN_LAMA = 5.65  # raw_gib run lama; hanya untuk gate ruang
need_local = source_gib + 3.0
need_output = SELECTED_GIB_RUN_LAMA + 2.0
same_fs = os.stat(PROJECT_ROOT).st_dev == os.stat(LOCAL_ROOT).st_dev
free_local, free_output = free_gib(LOCAL_ROOT), free_gib(PROJECT_ROOT)
print(f"Total file sumber: {source_gib:.2f} GiB | bebas cache: {free_local:.2f} GiB | bebas output: {free_output:.2f} GiB | filesystem sama: {same_fs}")
if same_fs:
    assert free_local >= need_local + need_output, f"Disk kurang: perlu {need_local + need_output:.1f} GiB"
else:
    assert free_local >= need_local, f"Disk cache kurang: perlu {need_local:.1f} GiB"
    assert free_output >= need_output, f"Disk output kurang: perlu {need_output:.1f} GiB"

environment = {"python": platform.python_version(), "platform": platform.platform(),
               "cpu_count": os.cpu_count(),
               "packages": {name: package_metadata.version(name) for name in
                            ["huggingface_hub", "pyarrow", "soundfile", "numpy", "pandas",
                             "transformers", "tokenizers", "scipy"]}}
atomic_json(CTX["audit"] / "download_environment.json", environment)
print("Konfigurasi dan daftar revision tersimpan.")
mark("catalog")
""")

# ------------------------------------------------------------------ metadata / selection / ingest
nb.md("## 5. Unduh sumber ke cache dan baca metadata (notebook 01 cell 5)")
nb.code(r"""
METADATA = build_metadata(CTX, CATALOG)
metadata_summary = METADATA.groupby(["source", "split"]).agg(
    n_source=("example_id", "count"), estimated_hours=("estimated_duration_s", lambda x: x.sum()/3600)
).reset_index()
display(metadata_summary)
mark("metadata")
""")

nb.md("## 6. Bekukan pilihan AMI train dan audit meeting (notebook 01 cell 6, verbatim)")
nb.code(r"""
AMI_SELECTION = freeze_selection(CTX, METADATA)
CHOSEN = selection_frame(METADATA, AMI_SELECTION)
meeting_overlap = check_meeting_splits(METADATA)
atomic_json(CTX["audit"] / "meeting_split_audit.json", meeting_overlap)
selection_summary = CHOSEN.groupby(["source", "split"]).agg(
    n_selected=("example_id", "count"),
    estimated_hours=("estimated_duration_s", lambda x: x.sum()/3600),
    n_meetings=("meeting_id", "nunique"),
    n_speakers_known=("speaker_id", "nunique")
).reset_index()
display(selection_summary)
print("Irisan meeting antar-split:", meeting_overlap)
print("Estimasi jam AMI train terpilih:", read_json(CTX["manifests"] / "selection_ami_train.json")["estimated_hours"])
mark("selection")
""")

nb.md("## 7. Simpan FLEURS, AMI train terpilih, AMI validation, AMI test (notebook 01 cell 7-10)")
nb.code(r"""
for split in SPLITS:
    ingest_split(CTX, CATALOG, CHOSEN, "fleurs", split)
ingest_split(CTX, CATALOG, CHOSEN, "ami", "train")
ingest_split(CTX, CATALOG, CHOSEN, "ami", "validation")
ingest_split(CTX, CATALOG, CHOSEN, "ami", "test")
mark("ingest")
""")

nb.md("## 8. Audit download dan coverage (notebook 01 cell 11, verbatim)")
nb.code(r"""
DOWNLOAD_SUMMARY, DOWNLOAD_AUDIT = final_audit(CTX, CATALOG, CHOSEN, verify_hash=True)
display(DOWNLOAD_SUMMARY)
print("Status:", DOWNLOAD_AUDIT["status"])
print("Audio ditolak:", DOWNLOAD_AUDIT["n_rejected"])
print("Duplikat PCM lintas split:", len(DOWNLOAD_AUDIT["pcm_cross_split_duplicates"]))
print(f"AMI train aktual: {DOWNLOAD_AUDIT['ami_train_actual_hours']:.4f} jam")
mark("download_audit")
""")

nb.md("## 9. Cek baca satu audio per sumber (pengganti preview audio notebook 01 cell 12)")
nb.code(r"""
for source_name in ("fleurs", "ami"):
    manifest_path = CTX["manifests"] / source_name / "train.jsonl"
    with manifest_path.open(encoding="utf-8") as handle:
        first = next(json.loads(line) for line in handle if line.strip())
    part = pq.ParquetFile(PROJECT_ROOT / first["raw_shard"])
    wanted_row = first["row_in_shard"]
    offset = 0
    for group in range(part.num_row_groups):
        n = part.metadata.row_group(group).num_rows
        if offset <= wanted_row < offset + n:
            sample = part.read_row_group(group).slice(wanted_row - offset, 1).to_pylist()[0]
            break
        offset += n
    else:
        raise RuntimeError("Locator audio tidak ditemukan dalam Parquet.")
    assert sample["example_id"] == first["example_id"]
    info = inspect_encoded_audio(sample["audio"]["bytes"])
    print(source_name.upper(), "|", sample["example_id"], "|", f"{info['duration_s']:.3f} detik", "|", sample["text_original"])
""")

nb.md("## 10. Handoff (notebook 01 cell 13)")
nb.code(r"""
if DOWNLOAD_AUDIT.get("status") != "download_complete":
    raise RuntimeError("Jalankan cell audit sampai selesai terlebih dahulu.")
handoff = {
    "data_version": "fleurs_ami_v1", "config_hash": CTX["config_hash"],
    "format": "parquet_with_original_audio_bytes", "project_root": str(PROJECT_ROOT),
    "sources": PINNED_SOURCES, "seed": SEED,
    "manifest_root": "datasets/manifests/download_v1",
    "audit_path": "datasets/audits/download_v1/download_audit.json",
    "raw_schema": [field.name for field in RAW_SCHEMA],
    "audio_locator": ["raw_shard", "row_in_shard"],
    "split_policy": "official splits preserved; no global random resplit",
    "preprocessing_done": False, "ready_for_training": False
}
atomic_json(CTX["manifests"] / "handoff_dataset.json", handoff)
print("Handoff tersimpan.")
""")

# ------------------------------------------------------------------ friend's nb02 data helpers
nb.md("## 11. Helper data dan preprocessing (notebook 02 cell 3, verbatim)")
nb.code(vendor("nb02_c6.py.txt"))

nb.md(r"""
## 12. Baca hasil download (notebook 02 cell 5)

`stage_raw` (salin Drive → disk lokal Colab) tidak diperlukan: shard sudah di disk lokal dan
hash-nya baru saja diverifikasi oleh `final_audit(verify_hash=True)`.
""")
nb.code(r"""
import importlib.metadata as metadata
MODEL_ID = "__MODEL_ID__"
MODEL_REVISION = "__MODEL_REVISION__"
REPORTS = PROJECT_ROOT / "reports_k1"
PREPARED_DIR = PROJECT_ROOT / "datasets/manifests/prepared_v1"
REPORTS.mkdir(parents=True, exist_ok=True)

download_audit, raw_records, shard_states, download_rejections = load_download(
    PROJECT_ROOT, EXPECTED_DOWNLOAD_CONFIG_HASH)
display(pd.DataFrame(download_audit['summary']))
print('Penolakan saat download:', len(download_rejections))
display(pd.DataFrame(download_rejections))
atomic_json(REPORTS / 'download_audit_copy.json', download_audit)
store = RawStore(PROJECT_ROOT)
""".replace("__MODEL_ID__", MODEL_ID).replace("__MODEL_REVISION__", MODEL_REVISION))

nb.md(r"""
## 13. Processor dan aturan preprocessing (notebook 02 cell 7, verbatim)

Hanya tokenizer/feature-extractor `openai/whisper-base.en` yang diunduh (bukan bobot model);
tokenizer dipakai untuk filter panjang label 448 token.
""")
nb.code(
    "from transformers import WhisperProcessor, set_seed\n"
    "from transformers.models.whisper.english_normalizer import EnglishTextNormalizer\n"
    + vendor("nb02_c14.py.txt")
)

nb.md("## 14. Audit preprocessing dan freeze manifest (notebook 02 cell 8, verbatim)")
nb.code(vendor("nb02_c16.py.txt") + "\nmark('preprocess')")

# ------------------------------------------------------------------ K1 extras
nb.md(r"""
## 15. Ringkasan K1: hash tambahan, arsip progress, ukuran output

- `id_level_sha256`: hash daftar terurut `(split, example_id, pcm_sha256, text_train)`, tidak
  bergantung pada serialisasi float (pembanding cadangan bila `manifest_sha256` berbeda).
- Folder `prepared_v1/progress` diarsipkan menjadi satu tar (tidak dibutuhkan K2/K3).
- Perbandingan dengan angka run lama di bawah hanya cek cepat; verifikasi resmi dilakukan oleh
  verifier lokal atas file output.
""")
nb.code(r"""
import hashlib, tarfile

def rows_digest(rows):
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest()

id_rows = {s: sorted((r['split'], r['example_id'], r['pcm_sha256'], r['text_train']) for r in frozen[s]) for s in SPLITS}
extra = {
    'id_level_sha256': rows_digest(sorted(row for s in SPLITS for row in id_rows[s])),
    'id_level_sha256_by_split': {s: rows_digest(id_rows[s]) for s in SPLITS},
    'example_id_sha256_by_split': {s: rows_digest(sorted(r['example_id'] for r in frozen[s])) for s in SPLITS},
    'preparation_key': preprocessing_audit['preparation_key'],
    'manifest_sha256': preprocessing_audit['manifest_sha256'],
    'counts': {s: len(frozen[s]) for s in SPLITS},
    'hours': {s: sum(r['duration_s'] for r in frozen[s]) / 3600 for s in SPLITS},
}
atomic_json(REPORTS / 'k1_extra_hashes.json', extra)

progress_dir = PREPARED_DIR / 'progress'
if progress_dir.exists():
    with tarfile.open(PREPARED_DIR / 'progress.tar.gz', 'w:gz') as archive:
        archive.add(progress_dir, arcname='progress')
    shutil.rmtree(progress_dir)

handoff['preprocessing_done'] = True
handoff['ready_for_training'] = bool(preprocessing_audit['ready_for_training'])
handoff['prepared_root'] = 'datasets/manifests/prepared_v1'
atomic_json(CTX['manifests'] / 'handoff_dataset.json', handoff)

REFERENCE_RUN_LAMA = {
    'config_hash': 'dc205f52d95ea51c2812ba5c550f43159948e4931ed3357df477956834bcea85',
    'preparation_key': 'a11c11db91a78156ac726ff0e88e5d56e61e72ad4fecbb06c6b755b685a5b593',
    'manifest_sha256': {'train': 'caf3ca27b765e474c543a75b737b51a6800be96c943ed697506b1ccd0ed0018e',
                        'validation': '54de2721441e719fc9a2a1839802b09c7797c6e89d9d9a5fcd57fe7fbbecfec9',
                        'test': '0fdcacdb94374d23764ca426bcb91a219ae6a27a3aed0d49e25dcde2944ec529'},
    'counts': {'train': 30033, 'validation': 13491, 'test': 13290},
}
quick = {
    'config_hash': download_audit['config_hash'] == REFERENCE_RUN_LAMA['config_hash'],
    'preparation_key': preprocessing_audit['preparation_key'] == REFERENCE_RUN_LAMA['preparation_key'],
    **{f'manifest_sha256_{s}': preprocessing_audit['manifest_sha256'][s] == REFERENCE_RUN_LAMA['manifest_sha256'][s] for s in SPLITS},
    **{f'count_{s}': len(frozen[s]) == REFERENCE_RUN_LAMA['counts'][s] for s in SPLITS},
}
print('Cek cepat vs run lama (bukan verifikasi resmi):', json.dumps(quick, indent=2))

mark('done')
n_files, n_bytes = 0, 0
for path in Path('/kaggle/working').rglob('*'):
    if path.is_file():
        n_files += 1
        n_bytes += path.stat().st_size
summary = {'timings_s': TIMINGS, 'output_files': n_files, 'output_gib': n_bytes / 2**30,
           'local_cache_root': str(LOCAL_ROOT), 'quick_check_vs_run_lama': quick,
           'environment': environment}
atomic_json(REPORTS / 'k1_summary.json', summary)
print(json.dumps(summary, indent=2))
""")

nb.write(HERE / "asr-whisper-k1-data.ipynb")
