# Naive Bayes - Kelompok 21

Implementasi Naive Bayes from scratch dengan NumPy untuk klasifikasi phishing pada dataset yang terdiri atas 8.021 data latih, 3.409 data uji, dan 81 fitur.

## Isi folder

| Berkas | Isi |
|---|---|
| `naive_bayes.py` | `NaiveBayes` (campuran kategorikal + Gaussian), `GaussianNaiveBayes`, `CategoricalNaiveBayes` |
| `preprocessing.py` | `EqualFrequencyDiscretizer` (diskretisasi fitur numerik) |
| `experiment.py` | `stratified_kfold_indices`, `roc_auc`, `cross_val_score`, `forward_feature_selection` |
| `visualization.py` | Mutual information, CMI, `plot_naive_bayes_graph` (bonus), `plot_class_conditional` |
| `test_naive_bayes.py` | Unit test |

## Cara menjalankan

Naive Bayes dilatih dan dievaluasi di [notebook klasifikasi](../../notebook/klasifikasi/G21_Antum_Intelligence.ipynb). Dari root repository:

```sh
pip install -r requirements.txt
python -m unittest -v src.naive_bayes.test_naive_bayes
jupyter notebook notebook/klasifikasi/G21_Antum_Intelligence.ipynb
```

Pemakaian langsung:

```python
from src.naive_bayes import CategoricalNaiveBayes
from src.naive_bayes.preprocessing import EqualFrequencyDiscretizer

disc = EqualFrequencyDiscretizer(n_bins=80).fit(X_train)          # fit hanya di train
model = CategoricalNaiveBayes(alpha=0.5).fit(disc.transform(X_train), y_train)
proba = model.predict_proba(disc.transform(X_test))               # test hanya di-transform

# Cost-sensitive: satu FN berbiaya dua kali satu FP (baris aktual, kolom prediksi)
pred_cs = model.predict_cost_sensitive(disc.transform(X_test), [[0, 1], [2, 0]])
```

## Implementasi

Prediksi mengikuti `v_NB = argmax_j P(v_j) Π_i P(a_i | v_j)` dari salindia, dihitung dalam ruang log agar tidak underflow. Probabilitas kategorikal memakai Laplace smoothing (`alpha`), sedangkan fitur numerik pada `GaussianNaiveBayes` dimodelkan dengan distribusi normal per kelas. Pada `NaiveBayes` campuran, nilai yang hilang dimarginalkan (fitur tersebut dilewati saat menghitung likelihood).

Model final adalah `CategoricalNaiveBayes` dengan fitur numerik yang didiskretisasi secara equal-frequency. Batas bin di-fit hanya pada data latih. Dengan `nan_strategy='keep'`, NaN tetap NaN dan dilewati saat menghitung likelihood; `nan_strategy='category'` menjadikannya kategori tersendiri. Model disimpan bersama discretizer dan daftar fitur dengan `save_model` dari `src/utils/model_io.py`.

## Hasil eksperimen

Tuning `n_bins`, `alpha`, dan cara menangani NaN memakai stratified 5-fold CV pada data latih. Konfigurasi terbaik adalah `n_bins=80`, `alpha=0,5`, `nan_strategy='keep'` (ROC-AUC CV 0,9692). Sequential forward selection kemudian memilih 22 dari 81 fitur (ROC-AUC CV 0,9832).

### Validasi

| Model | ROC-AUC | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Gaussian NB (log1p + imputasi) | 0,9195 | 0,7794 | 0,9094 | 0,6228 | 0,7393 |
| Mixed NB (NaN dimarginalkan) | 0,9310 | 0,8280 | 0,9064 | 0,7333 | 0,8107 |
| Categorical NB dasar (n_bins=10, alpha=1) | 0,9560 | 0,8928 | 0,8962 | 0,8896 | 0,8929 |
| Categorical NB final (22 fitur) | 0,9804 | 0,9340 | 0,9321 | 0,9367 | 0,9344 |

Dengan input yang identik, prediksi from scratch 100% sama dengan `GaussianNB` dan `CategoricalNB` scikit-learn. Selisih probabilitas maksimum di bawah 3 × 10⁻⁵.

### Cost-sensitive classification

Biaya dihitung sebagai `2 × FN + FP`. Pada data validasi, total biaya untuk argmax posterior adalah 157, aturan risiko Bayes minimum (threshold teoretis 1/3) 158, dan threshold empiris dari prediksi out-of-fold (0,26) 154. Threshold empiris menaikkan recall dari 0,9367 menjadi 0,9516.

## Output

Model final dilatih ulang pada seluruh data latih.

- Model (model, discretizer, daftar fitur): [pickle](../../output/naive_bayes/model.pkl), [JSON](../../output/naive_bayes/model.json); [submission](../../output/naive_bayes/submission.csv)
- [Graf Naive Bayes](../../output/naive_bayes/nb_graph.png) (bonus): hubungan kelas dengan 22 fitur terpilih beserta dependensi bersyarat antarfitur

## Referensi

- Maulidevi, N. U. (2024). *Bayes Net*. Salindia IF3170 Inteligensi Artifisial, ITB.
- Dougherty, J., Kohavi, R., & Sahami, M. (1995). Supervised and Unsupervised Discretization of Continuous Features. *Proceedings of ICML 1995*.
- Kohavi, R., & John, G. H. (1997). [Wrappers for Feature Subset Selection](https://doi.org/10.1016/S0004-3702(97)00043-X). *Artificial Intelligence*, 97(1–2), 273–324.
- Elkan, C. (2001). [The Foundations of Cost-Sensitive Learning](https://ijcai.org/proceedings/2001/133).
