# Tugas Besar 2 IF3070 Dasar Inteligensi Artifisial

## Cara Menjalankan

```sh
pip install -r requirements.txt
jupyter notebook notebook/klasifikasi/G21_Antum_Intelligence.ipynb   # KNN, C4.5, Naive Bayes
jupyter notebook notebook/regresi/G21_Antum_Intelligence.ipynb       # Linear Regression
```

Sel setup di tiap notebook menemukan root repository secara otomatis, jadi notebook bisa dibuka dari folder mana pun (termasuk Colab setelah `git clone`). Hasil tuning C4.5 disimpan di `output/dtl/tuning/` dan dipakai ulang selama data, kode, dan versi library tidak berubah. Ubah `ULANG_TUNING_C45 = True` di notebook klasifikasi untuk mengulang tuning secara manual.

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

Di setiap folder algoritma, `<algoritma>.py` berisi model, `preprocessing.py` transformasi data khusus algoritma tersebut, `experiment.py` validasi dan tuning, serta `visualization.py` gambar untuk bonus. Setiap model disimpan dalam dua format dengan `save_model`/`load_model` dari `src/utils/model_io.py`: pickle (`.pkl`) dan JSON (`.json`) yang bisa dibaca manusia. Pemuat JSON hanya merekonstruksi class dari `src`, `sklearn`, dan `numpy`. Tabel dan grafik analisis lain ditampilkan langsung di notebook.

Penjelasan implementasi, hasil eksperimen, dan referensi tiap algoritma ada di README masing-masing folder: [DTL](src/dtl/README.md), [KNN](src/knn/README.md), [Naive Bayes](src/naive_bayes/README.md), dan [Linear Regression](src/linear_regression/README.md).
