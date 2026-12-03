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

Fitur numerik diimputasi median dan distandarisasi, sedangkan fitur kategorikal diimputasi modus dan di-one-hot. Semua transformasi di-fit hanya pada data latih. Model disimpan bersama preprocessor dengan `save_model` dari `src/utils/model_io.py`.

## Hasil eksperimen

Penalti dan `alpha ∈ {0,0001; 0,001; 0,01; 0,1}` dipilih dengan 5-fold CV berdasarkan RMSE terkecil. Konfigurasi terbaik adalah L2 dengan `alpha = 0,001` (RMSE CV 1,71129).

### Validasi

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| From scratch, tanpa regularisasi (GD) | 1,32210 | 1,69646 | 0,94102 |
| From scratch, tanpa regularisasi (normal equation) | 1,32209 | 1,69646 | 0,94102 |
| From scratch, L1 (GD) | 1,32211 | 1,69646 | 0,94102 |
| From scratch, L2 (GD) | 1,32217 | 1,69607 | 0,94105 |
| scikit-learn `LinearRegression` | 1,32209 | 1,69646 | 0,94102 |
| scikit-learn `Lasso` | 1,32211 | 1,69645 | 0,94102 |
| scikit-learn `Ridge` | 1,32216 | 1,69607 | 0,94105 |

Selisih prediksi terbesar antara from scratch dan scikit-learn di bawah 0,007 poin rating. Plot predicted vs actual dan residual ada di notebook.

## Output

Model final dilatih pada seluruh data latih.

- Model (koefisien, intercept, preprocessor): [pickle](../../output/linear_regression/model.pkl), [JSON](../../output/linear_regression/model.json); [submission](../../output/linear_regression/submission.csv)

## Referensi

- Beck, A., & Teboulle, M. (2009). [A Fast Iterative Shrinkage-Thresholding Algorithm for Linear Inverse Problems](https://doi.org/10.1137/080716542). *SIAM Journal on Imaging Sciences*, 2(1), 183–202.
