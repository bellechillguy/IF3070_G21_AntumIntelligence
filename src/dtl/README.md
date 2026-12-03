# DTL C4.5 - Kelompok 21

Implementasi C4.5 from scratch dengan NumPy untuk klasifikasi phishing pada dataset yang terdiri atas 8.021 data latih, 3.409 data uji, dan 81 fitur.

## Isi folder

| Berkas | Isi |
|---|---|
| `c45.py` | Class `C45` (gain ratio, split numerik dan kategorikal, missing values, pruning) |
| `preprocessing.py` | `read_data`, `prepare` (sentinel `-1` menjadi NaN), `feature_types` |
| `experiment.py` | Tuning dengan CV (`run_study`), threshold cost-sensitive, dan `final_model` |
| `visualization.py` | `draw_tree` untuk gambar pohon dengan parameter `top_n` (bonus) |
| `test_c45.py` | Unit test |

## Cara menjalankan

Loader membaca `train.csv` dan `test.csv` dari `data/raw/phishing_url/`. Gunakan `PHISHING_DATA_DIR` untuk memilih lokasi lain. Submission mengikuti urutan ID pada `test.csv` atau, jika tersedia, pada `sample_submission.csv`. Dari root repository:

```sh
pip install -r requirements.txt
python -m unittest -v src.dtl.test_c45
python -m src.dtl.experiment
```

Di [notebook klasifikasi](../../notebook/klasifikasi/G21_Antum_Intelligence.ipynb), biarkan `ULANG_TUNING_C45 = False` untuk memakai hasil tuning yang masih cocok. Pilih `True` kalau ingin menjalankan semua fold lagi. Sel **Model final C4.5** di bagian **Kaggle Submission** menyimpan model, gambar pohon, dan submission di `output/dtl/`.

## Implementasi

Pemilihan atribut menggunakan gain ratio setelah penyaringan information gain. Threshold numerik dihitung dengan cumulative class weights, sedangkan atribut kategorikal memakai multiway split. Missing values ditangani dengan fractional weights dan pohon dipangkas dengan error-based pruning. ID dan target tidak digunakan sebagai fitur; sentinel `-1` pada kolom tertentu diubah menjadi NaN. Model disimpan dan dimuat dengan `BaseModel` dari `src/utils/model_io.py`.

## Hasil eksperimen

Pengujian 60 konfigurasi memakai stratified 3-fold CV (seed 42) dan 1.605 data holdout. Skor seleksi adalah rata-rata ROC-AUC dikurangi 0,1 kali standar deviasi antar-fold.

| Konfigurasi | ROC-AUC CV |
|---|---:|
| Baseline | 0,91428 |
| + Smoothing 3 | 0,96377 |
| + MDL correction | 0,96620 |
| + Seleksi 25% fitur | 0,96867 |
| + Minimum gain 0,01 | 0,96939 |

Model akhir memakai CF 0,25, minimum split 2, dan minimum leaf 2. Feature engineering dan subtree raising menurunkan skor kombinasi sehingga tidak dipakai.

### Holdout

| Model | ROC-AUC | Accuracy | F1 |
|---|---:|---:|---:|
| C4.5 baseline | 0,93663 | 0,92399 | 0,92451 |
| C4.5 optimized | 0,97009 | 0,92897 | 0,92757 |
| sklearn (ccp_alpha=0,004) | 0,96317 | 0,91028 | 0,91100 |

Threshold 0,5 untuk accuracy dan F1. Pembanding sklearn memakai `DecisionTreeClassifier(criterion='entropy', ccp_alpha=...)` dengan imputasi median.

### Cost-sensitive classification

Biaya dihitung sebagai `2 × FN + FP`. Untuk probabilitas terkalibrasi, threshold teoretisnya adalah `1/3`. Threshold empiris (0,25) meminimalkan biaya pada prediksi out-of-fold data latih. Pada holdout, biaya turun dari 190 (threshold 0,5) menjadi 182 (1/3) dan 170 (0,25). Submission memakai probabilitas phishing dari `predict_proba()`.

## Output

Model dilatih pada seluruh data latih (335 node, 168 leaf, kedalaman 21). `top_n` membatasi cabang pada visualisasi tanpa mengubah pohon.

- Model: [pickle](../../output/dtl/model.pkl), [JSON](../../output/dtl/model.json); [tree](../../output/dtl/tree.png), [submission](../../output/dtl/submission.csv)
- [Konfigurasi](../../output/dtl/tuning/config.json), [validasi dan ablation](../../output/dtl/tuning/validation.csv), [holdout](../../output/dtl/tuning/holdout.csv)

## Referensi

- Quinlan, J. R. (1993). *C4.5: Programs for Machine Learning*. Morgan Kaufmann.
- Quinlan, J. R. (1996). [Improved Use of Continuous Attributes in C4.5](https://arxiv.org/abs/cs/9603103).
- Provost, F., & Domingos, P. (2003). [Tree Induction for Probability-Based Ranking](https://homes.cs.washington.edu/~pedrod/papers/mlj03a.pdf).
- Elkan, C. (2001). [The Foundations of Cost-Sensitive Learning](https://ijcai.org/proceedings/2001/133).
- Mohammad et al. (2014). [Intelligent Rule-Based Phishing Websites Classification](https://doi.org/10.1049/iet-ifs.2013.0202).
- Alazaidah et al. (2026). [Identifying Key Features for Phishing Website Detection Through Feature Selection Techniques](https://doi.org/10.3389/fcomp.2025.1687867).
- Bergstra, J., & Bengio, Y. (2012). [Random Search for Hyper-Parameter Optimization](https://jmlr.org/papers/v13/bergstra12a.html).
