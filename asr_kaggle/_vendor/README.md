# _vendor

Salinan **verbatim** sel kode dari notebook teman (dipakai dengan izin):

- `nb01_c6.py.txt` = `01_Download_Dataset.ipynb`, cell indeks 6 (0-based).
- `nb02_cN.py.txt` = `02_ASR_Training_Evaluation.ipynb`, cell indeks N.

Diekstrak otomatis dari JSON notebook (bukan diketik ulang). Jangan diedit.
Perubahan untuk Kaggle diterapkan oleh build script (`asr_kaggle/common.py::patch`)
sebagai pasangan old/new yang wajib cocok tepat satu kali, sehingga setiap deviasi dari
kode asli tertulis eksplisit di build script.

Akhiran `.py.txt` dipakai agar ruff tidak me-lint kode pihak ketiga ini.
