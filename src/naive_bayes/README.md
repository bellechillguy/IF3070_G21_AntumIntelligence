# Naive Bayes (Anggota 4)

Implementasi Naive Bayes **from scratch** (NumPy saja) untuk task klasifikasi phishing URL.

## Isi folder

| Berkas | Isi |
|---|---|
| `naive_bayes.py` | `NaiveBayes` (mixed kategorikal + Gaussian), `GaussianNaiveBayes`, `CategoricalNaiveBayes` |
| `preprocessing.py` | `EqualFrequencyDiscretizer`, `stratified_kfold_indices`, `cross_val_score`, `forward_feature_selection` |
| `visualization.py` | Mutual information, CMI, `plot_naive_bayes_graph` (bonus graf fitur–kelas), `plot_class_conditional` |

Notebook: `notebook/naive_bayes.ipynb` · Hasil run: `output/naive_bayes/` · Model: `output/models/naive_bayes_*`
· Draf laporan: `docs/laporan_naive_bayes.md` · Test: `tests/test_naive_bayes.py`

## Pemakaian singkat

```python
from src.naive_bayes import CategoricalNaiveBayes
from src.naive_bayes.preprocessing import EqualFrequencyDiscretizer

disc = EqualFrequencyDiscretizer(n_bins=80).fit(X_train)          # fit hanya di train
model = CategoricalNaiveBayes(alpha=0.5).fit(disc.transform(X_train), y_train)
pred = model.predict(disc.transform(X_test))                       # test hanya di-transform
proba = model.predict_proba(disc.transform(X_test))

# Cost-sensitive: satu FN berbiaya dua kali satu FP (baris aktual, kolom prediksi)
pred_cs = model.predict_cost_sensitive(disc.transform(X_test), [[0, 1], [2, 0]])

model.save("output/models/nb.pkl")            # atau .json
model = CategoricalNaiveBayes.load("output/models/nb.pkl")
```

## Save/load untuk class anggota lain

Cukup warisi `BaseModel` dari `src/utils/model_io.py`:

```python
from src.utils.model_io import BaseModel

class DecisionTreeLearning(BaseModel):     # juga LogisticRegression, LinearRegression, dst.
    ...

model.save("output/models/dtl.pkl")        # pickle
model.save("output/models/dtl.json")       # JSON human-readable (node bersarang didukung)
model = DecisionTreeLearning.load("output/models/dtl.pkl")
```

Untuk model scikit-learn atau objek lain gunakan `save_model(obj, path)` / `load_model(path)`.
Syarat format JSON: class harus berada di dalam package `src` dan atributnya berupa tipe dasar Python,
ndarray/scalar NumPy, list/tuple/dict, atau objek lain (mis. `Node`) yang juga berada di `src`.

## Menjalankan

```bash
pip install numpy pandas scikit-learn matplotlib   # dependensi
python -m pytest tests -q                           # 9 unit test
jupyter notebook notebook/naive_bayes.ipynb         # atau buka di Colab setelah git clone repo
```

Di Colab: `!git clone https://github.com/bellechillguy/IF3070_G21_AntumIntelligence.git` lalu
`%cd IF3070_G21_AntumIntelligence/notebook` sebelum menjalankan sel pertama. Sel setup akan menemukan root repo
secara otomatis.
