# Tugas Besar 2 IF3070 Dasar Inteligensi Artifisial

<img width="1452" height="368" alt="Image" src="https://github.com/user-attachments/assets/d0ccfb1d-d6f8-4113-b910-f8fe215548c3" />

Repository Kelompok 21 berisi implementasi *from scratch* untuk dua persoalan. KNN, C4.5, dan Naive Bayes digunakan untuk mengklasifikasikan URL phishing. Linear Regression digunakan untuk memprediksi rating pemain sepak bola. Kedua notebook mencakup preprocessing, pelatihan, evaluasi, dan pembuatan submission Kaggle.

## Setup

Dari root repository, buat dan aktifkan virtual environment. Di macOS atau Linux, jalankan:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Di Windows PowerShell, gunakan `py -m venv .venv` dan `.venv\Scripts\Activate.ps1`, lalu jalankan perintah instalasi yang sama.

## Cara Menjalankan

Buka salah satu notebook berikut di VS Code dengan ekstensi Jupyter. Pilih kernel Python dari `.venv`, lalu klik **Run All** agar preprocessing, pelatihan, dan ekspor berjalan berurutan.

| Persoalan | Notebook | File submission |
| --- | --- | --- |
| Klasifikasi URL phishing | [Notebook klasifikasi](notebook/klasifikasi/G21_Antum_Intelligence.ipynb) | `output/knn/submission.csv`, `output/dtl/submission.csv`, atau `output/naive_bayes/submission.csv`, sesuai model yang dipilih |
| Prediksi rating pemain | [Notebook regresi](notebook/regresi/G21_Antum_Intelligence.ipynb) | `output/linear_regression/submission.csv` |

Jika memakai Jupyter Notebook di browser, jalankan `python -m pip install notebook` di virtual environment yang aktif, lalu buka notebook yang dipilih dengan `jupyter notebook`.

Hasil tuning C4.5 disimpan di `output/dtl/tuning/` dan dipakai ulang selama data, kode, dan versi library tidak berubah. Ubah `ULANG_TUNING_C45 = True` di notebook klasifikasi untuk mengulang tuning secara manual.

Unit test dijalankan dari root repository:

```sh
python -m unittest discover -s src -t . -p 'test_*.py'
```

## Struktur Repository

```
data/
├── raw/{phishing_url,player_rating}/        # dataset Kaggle (train.csv, test.csv)
└── processed/{phishing_url,player_rating}/  # hasil cleaning/preprocessing
notebook/
├── klasifikasi/G21_Antum_Intelligence.ipynb # phishing URL: KNN, C4.5, Naive Bayes
└── regresi/G21_Antum_Intelligence.ipynb     # player rating: Linear Regression
src/                                         # implementasi from scratch (diimpor notebook)
├── dtl/               # c45.py, preprocessing.py, experiment.py, visualization.py, test_c45.py
├── knn/               # knn.py
├── linear_regression/ # linear_regression.py, test_linear_regression.py
├── naive_bayes/       # naive_bayes.py, preprocessing.py, experiment.py, visualization.py, test_naive_bayes.py
├── preprocessing/     # pipeline preprocessing tiap dataset
└── utils/             # model_io.py (save/load .pkl dan .json), test_model_io.py
output/                                      # hasil run, satu folder per algoritma (sama dengan src/)
├── preprocessing/     # skor fitur dan evaluasi preprocessing tiap dataset
├── dtl/               # model.pkl/.json, submission.csv, tree.png, tuning/ (hasil tuning C4.5)
├── knn/               # model.pkl/.json, submission.csv
├── naive_bayes/       # model.pkl/.json, submission.csv, nb_graph.png
└── linear_regression/ # model.pkl/.json, submission.csv (Kaggle regresi)
```

Pada folder DTL dan Naive Bayes, `preprocessing.py` berisi transformasi data khusus model, `experiment.py` menangani validasi dan tuning, dan `visualization.py` menghasilkan gambar untuk bonus. Setiap model disimpan dalam dua format dengan `save_model`/`load_model` dari `src/utils/model_io.py`: pickle (`.pkl`) dan JSON (`.json`) yang bisa dibaca manusia. Pemuat JSON hanya merekonstruksi class dari `src`, `sklearn`, dan `numpy`. Tabel dan grafik analisis lain ditampilkan langsung di notebook.

Penjelasan implementasi, hasil eksperimen, dan referensi tiap algoritma ada di README masing-masing folder: [DTL](src/dtl/README.md), [KNN](src/knn/README.md), [Naive Bayes](src/naive_bayes/README.md), dan [Linear Regression](src/linear_regression/README.md).

## Pembagian Tugas

| NIM | Nama | Tugas yang dikerjakan |
| --- | --- | --- |
| 18224001 | Nisrina Zakiyah | Mengimplementasikan DTL C4.5 dan bonus visualisasi pohon, menulis bagian laporan untuk keduanya, merapikan struktur repository dan notebook, serta mengintegrasikan notebook phishing. |
| 18224083 | Antania Hanjani Yustika Putri | Mengimplementasikan KNN Classifier, menulis bagian laporan KNN, merapikan struktur dan penjelasan notebook agar mudah dibaca, serta membuat template laporan. |
| 18224017 | Naomi Azzahra | Menyiapkan repository, mengerjakan EDA dan preprocessing data, serta menulis bagian Deskripsi Persoalan pada laporan. |
| 18224097 | Lukman Hakim Syah Ardhana | Mengimplementasikan Naive Bayes, save/load model, serta bonus graf fitur dan cost-sensitive classification. Menulis bagian laporan Naive Bayes dan merapikan struktur akhir repository. |
| 18224024 | Danya Damaris | Mengimplementasikan Linear Regression dan regularisasi, membandingkan hasilnya dengan scikit-learn, serta mengerjakan preprocessing dan submission Kaggle untuk regresi. |
