# DTL C4.5 - Kelompok 21

## Cara menjalankan

Gunakan Python 3.12. Simpan ketiga CSV Kaggle di `data/classification/`, atau atur `PHISHING_DATA_DIR` ke folder dataset. Jalankan perintah berikut dari root repositori.

```sh
python -m pip install numpy==2.3.5 pandas==2.2.3 scikit-learn==1.9.1 matplotlib==3.11.2 ipykernel==7.4.0
python -m unittest -v src.dtl.test_c45
python -m src.dtl.experiment
```

Perintah terakhir menjalankan tuning, melatih ulang model pada seluruh data latih, lalu menulis model dan `output/dtl/submission.csv`. Untuk melihat langkah tuning dan evaluasi beserta visualisasinya, jalankan [notebook kelompok](../../notebook/G21_Antum_Intelligence.ipynb).

## Implementasi

C4.5 dibuat dengan NumPy. Atribut dipilih berdasarkan gain ratio setelah penyaringan information gain. Threshold numerik dicari menggunakan cumulative class weights, sedangkan atribut kategorikal memakai multiway split. Missing values ditangani dengan fractional weights. Pohon dipangkas menggunakan error-based pruning.

Dataset memiliki 8.021 data latih, 3.409 data uji, dan 81 fitur. Kolom ID dan target tidak digunakan sebagai fitur. Sentinel `-1` pada kolom tertentu diubah menjadi NaN.

## Eksperimen

Sebanyak 60 konfigurasi C4.5 diuji dengan stratified 3-fold cross-validation (seed 42). Sebanyak 1.605 data disisihkan sebagai holdout. Pemilihan model memakai rata-rata ROC-AUC dikurangi 0,1 kali standar deviasi antar-fold.

| Konfigurasi | ROC-AUC validasi |
|---|---:|
| Baseline | 0,91428 |
| + Smoothing 3 | 0,96377 |
| + MDL correction | 0,96620 |
| + Seleksi 25% fitur | 0,96867 |
| + Minimum gain 0,01 | 0,96939 |

Smoothing memberi peningkatan terbesar. Feature engineering dan subtree raising tidak dipakai pada model akhir karena menurunkan skor saat dikombinasikan. Pruning tetap aktif dengan confidence factor 0,25, minimum split 2 dan minimum leaf 2.

### Uji fitur turunan satu per satu

Jalankan `python -m src.dtl.feature_study` dari root. Pengujian memakai konfigurasi pada `output/dtl/config.json`. Setiap fitur turunan dibandingkan dengan kontrol pada seleksi 25%, 50%, dan 100%. Kolom `splits_using_feature` menunjukkan jumlah node yang benar-benar memakai fitur tersebut. ROC-AUC dihitung dari probabilitas phishing sebelum threshold.

Pada tiga fold awal, kandidat harus memperbaiki rata-rata ROC-AUC dan menang di sedikitnya dua fold terhadap konfigurasi submission awal. Kandidat dengan rata-rata tertinggi kemudian dibandingkan dengan kontrol pada seed 73 dan 101, memakai data pengembangan yang sama. Pelatihan final kandidat hanya dilakukan jika syarat kenaikan rata-rata dan dua kemenangan per seed juga terpenuhi pada kedua pengulangan. Hasil per fold dan keputusan tersimpan di `output/dtl/feature_study/`.

Pada seed 42, dari 18 kombinasi (kontrol dan lima fitur turunan pada tiga fraksi seleksi), tidak ada kandidat yang melampaui rata-rata ROC-AUC kontrol 0,96939. Karena itu, hanya kontrol yang dievaluasi ulang pada seed 73 dan 101. Eksperimen ini mempertahankan submission yang sudah ada. [Hasil per fold](../../output/dtl/feature_study/folds.csv), [Keputusan](../../output/dtl/feature_study/decision.json)

### Hasil holdout

| Model | ROC-AUC | Accuracy | F1 |
|---|---:|---:|---:|
| C4.5 baseline | 0,93663 | 0,92399 | 0,92451 |
| C4.5 optimized | 0,97009 | 0,92897 | 0,92757 |
| sklearn (ccp_alpha=0,004) | 0,96317 | 0,91028 | 0,91100 |

Accuracy dan F1 dihitung pada threshold 0,5. Model sklearn menggunakan entropy dan imputasi median.

Pada leaderboard publik Kaggle, submission G21 memperoleh ROC-AUC **0,97637** pada tangkapan layar 28 November 2026. Skor holdout **0,97009** dihitung pada 1.605 baris yang disisihkan dari data latih.

### Cost-sensitive classification

Biaya dihitung dengan `2 * FN + FP`

| Threshold | FN | FP | Biaya holdout |
|---|---:|---:|---:|
| 0,50 | 76 | 38 | 190 |
| 1/3 | 62 | 58 | 182 |
| 0,25 | 50 | 70 | 170 |

Threshold 0,25 dipilih berdasarkan validasi. Submission memakai kolom probabilitas kelas phishing dari `predict_proba()` untuk menghitung ROC-AUC.

## Output

Model dilatih ulang pada seluruh data latih dan disimpan di `output/models/c45.pkl`. Hasilnya memiliki 335 node, 168 leaf, dan kedalaman 21. Visualisasi membatasi jumlah cabang melalui `top_n` tanpa mengubah pohon.

- [Hasil validasi dan ablation](../../output/dtl/validation.csv)
- [Evaluasi holdout](../../output/dtl/holdout.csv)
- [Eksperimen biaya](../../output/dtl/cost_thresholds.csv)
- [Konfigurasi](../../output/dtl/config.json)
- [Model](../../output/models/c45.pkl), [gambar tree](../../output/dtl/tree.png), dan [submission](../../output/dtl/submission.csv)

## Referensi

- Quinlan, J. R. (1996). [Improved Use of Continuous Attributes in C4.5](https://arxiv.org/abs/cs/9603103).
- Provost, F., & Domingos, P. (2003). [Tree Induction for Probability-Based Ranking](https://homes.cs.washington.edu/~pedrod/papers/mlj03a.pdf).
- Elkan, C. (2001). [The Foundations of Cost-Sensitive Learning](https://ijcai.org/proceedings/2001/133).
- Mohammad et al. (2014). [Intelligent Rule-Based Phishing Websites Classification](https://doi.org/10.1049/iet-ifs.2013.0202).
- Alazaidah et al. (2026). [Identifying Key Features for Phishing Website Detection Through Feature Selection Techniques](https://doi.org/10.3389/fcomp.2025.1687867).
- Bergstra, J., & Bengio, Y. (2012). [Random Search for Hyper-Parameter Optimization](https://jmlr.org/papers/v13/bergstra12a.html).
