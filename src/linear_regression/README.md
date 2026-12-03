# Linear Regression - Kelompok 21

Implementasi Linear Regression from scratch dengan NumPy untuk regresi rating pemain sepak bola pada dataset yang terdiri atas 12.883 data latih, 5.522 data uji, dan 48 fitur.

## Isi folder

| Berkas | Isi |
|---|---|
| `linear_regression.py` | `linreg_fit` (batch gradient descent atau normal equation, L1/L2), `linreg_predict` |
| `test_linear_regression.py` | Unit test (dibandingkan dengan `LinearRegression`, `Ridge`, dan `Lasso`) |

## Cara menjalankan

Linear Regression dilatih dan dievaluasi di [notebook regresi](../../notebook/regresi/G21_Antum_Intelligence.ipynb). Dari root repository:

```sh
pip install -r requirements.txt
python -m unittest -v src.linear_regression.test_linear_regression
jupyter notebook notebook/regresi/G21_Antum_Intelligence.ipynb
```

Pemakaian langsung:

```python
from src.linear_regression import linreg_fit, linreg_predict

coef, intercept = linreg_fit(X_train_scaled, y_train, solver='gd', penalty='l2', alpha=0.001)
prediction = linreg_predict(X_test_scaled, coef, intercept)
```

## Implementasi

Cost tanpa regularisasi adalah `1/(2n) · SSE`. Penalti L1 menambahkan `alpha · Σ|w|`, sedangkan L2 menambahkan `alpha/2 · Σw²`. Data dipusatkan sebelum pelatihan, lalu intercept dihitung di akhir sehingga tidak ikut diregularisasi.

- **`solver='gd'`**: batch gradient descent dengan learning rate default `1/L` (L adalah eigenvalue terbesar matriks Gram `XᵀX/n`, ditambah `alpha` untuk L2). Untuk L1 dipakai langkah soft-thresholding. Iterasi berhenti saat perubahan bobot terbesar di bawah `tol`.
- **`solver='normal'`**: normal equation sebagai pembanding (tanpa penalti atau dengan L2).

Preprocessing (di-fit ulang di setiap fold dan hanya pada data latih):

1. Kolom uang (`nilai_pasar`, `gaji`, `klausul_pelepasan`) di-log1p, dan posisi kiri/kanan digabung (mis. Bek Kanan dan Bek Kiri menjadi Bek Sayap).
2. Nilai numerik yang hilang diimputasi dengan `IterativeImputer`. `posisi_utama` yang kosong diganti peluang tiap posisi dari `LogisticRegression` berbasis atribut skill.
3. Ditambahkan suku polinomial (usia, potensi, reaksi, kolom uang), indikator missing, one-hot `kaki_dominan` dan `tipe_badan`, serta interaksi skill × posisi.
4. Semua fitur distandarisasi lalu direduksi dengan PCA (komponen dengan varians hampir nol dibuang), sehingga menghasilkan 375 fitur.

Model disimpan bersama state preprocessing dengan `save_model` dari `src/utils/model_io.py`.

## Hasil eksperimen

Penalti dan `alpha ∈ {0,0001; 0,001; 0,01; 0,1}` dipilih dengan 5-fold CV berdasarkan RMSE terkecil. Konfigurasi terbaik adalah L1 dengan `alpha = 0,0001` (RMSE CV 0,41003). Preprocessing baru menurunkan RMSE CV dari 1,7115 (imputasi median + one-hot saja) menjadi 0,4100.

### Validasi

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| From scratch, tanpa regularisasi (GD) | 0,32428 | 0,40830 | 0,99658 |
| From scratch, tanpa regularisasi (normal equation) | 0,32428 | 0,40830 | 0,99658 |
| From scratch, L1 (GD) | 0,32424 | 0,40827 | 0,99658 |
| From scratch, L2 (GD) | 0,32426 | 0,40828 | 0,99658 |
| scikit-learn `LinearRegression` | 0,32428 | 0,40830 | 0,99658 |
| scikit-learn `Lasso` | 0,32424 | 0,40827 | 0,99658 |
| scikit-learn `Ridge` | 0,32426 | 0,40828 | 0,99658 |

Selisih prediksi terbesar antara from scratch dan scikit-learn di bawah 3 × 10⁻¹³ poin rating. Plot predicted vs actual dan residual ada di notebook.

## Output

Model final dilatih pada seluruh data latih.

- Model (koefisien, intercept, preprocessor): [pickle](../../output/linear_regression/model.pkl), [JSON](../../output/linear_regression/model.json); [submission](../../output/linear_regression/submission.csv)

## Referensi

- Beck, A., & Teboulle, M. (2009). [A Fast Iterative Shrinkage-Thresholding Algorithm for Linear Inverse Problems](https://doi.org/10.1137/080716542). *SIAM Journal on Imaging Sciences*, 2(1), 183–202.
- Pedregosa, F., et al. (2011). [Scikit-learn: Machine Learning in Python](https://jmlr.org/papers/v12/pedregosa11a.html). *Journal of Machine Learning Research*, 12, 2825–2830.
- Scikit-learn Developers. [Imputation of Missing Values](https://scikit-learn.org/stable/modules/impute.html) (`IterativeImputer`). *Scikit-learn User Guide*.
