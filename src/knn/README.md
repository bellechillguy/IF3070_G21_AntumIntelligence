# KNN - Kelompok 21

Implementasi K-Nearest Neighbors from scratch dengan NumPy untuk klasifikasi phishing pada dataset yang terdiri atas 8.021 data latih, 3.409 data uji, dan 81 fitur.

## Isi folder

| Berkas | Isi |
|---|---|
| `knn.py` | Class `KNNClassifier` (jarak Euclidean, Manhattan, dan Minkowski) |

## Cara menjalankan

KNN dilatih dan dievaluasi di [notebook klasifikasi](../../notebook/klasifikasi/G21_Antum_Intelligence.ipynb). Dari root repository:

```sh
pip install -r requirements.txt
jupyter notebook notebook/klasifikasi/G21_Antum_Intelligence.ipynb
```

Pemakaian langsung:

```python
from src.knn import KNNClassifier

model = KNNClassifier(k=11, metric='manhattan').fit(X_train_scaled, y_train)
label = model.predict(X_test_scaled)            # voting mayoritas
proba = model.predict_prob(X_test_scaled)       # proporsi tetangga berlabel 1
```

## Implementasi

`fit()` hanya menyimpan data latih. Untuk setiap data uji, `predict()` menghitung jarak ke semua data latih, mengambil `k` tetangga terdekat, lalu memilih label dengan suara terbanyak. Jika suara seri, label terkecil dipilih. `predict_prob()` mengembalikan proporsi tetangga berlabel phishing dan dipakai sebagai skor ROC-AUC.

KNN sensitif terhadap skala fitur, sehingga data diimputasi dengan median lalu distandarisasi dengan `StandardScaler`. Keduanya di-fit hanya pada data latih di setiap fold. Imputer, scaler, dan urutan fitur disimpan bersama model dengan `save_model` dari `src/utils/model_io.py`.

## Hasil eksperimen

Jumlah tetangga `k ∈ {1, 3, 5, 7, 9, 11}` dan metrik jarak (Euclidean, Manhattan) dipilih dengan stratified 3-fold CV pada bagian latih. Lima konfigurasi terbaik:

| k | Metrik | ROC-AUC CV |
|---:|---|---:|
| 11 | Manhattan | 0,9787 |
| 9 | Manhattan | 0,9786 |
| 7 | Manhattan | 0,9778 |
| 5 | Manhattan | 0,9726 |
| 3 | Manhattan | 0,9631 |

Manhattan unggul di semua nilai `k` dibanding Euclidean (terbaik 0,9627 pada `k = 11`).

### Holdout

| Model | ROC-AUC | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| KNN from scratch (k=11, Manhattan) | 0,9760 | 0,9352 | 0,9410 | 0,9293 | 0,9351 |
| `KNeighborsClassifier` scikit-learn | 0,9760 | 0,9352 | 0,9410 | 0,9293 | 0,9351 |

Prediksi from scratch dan scikit-learn 100% sama pada 1.605 data holdout.

### Cost-sensitive classification

Biaya dihitung sebagai `2 × FN + FP`. Threshold teoretis `1/3` dan threshold empiris dari prediksi out-of-fold (0,3636) sama-sama menurunkan FN dari 57 menjadi 30 dengan FP naik dari 47 menjadi 81, sehingga biaya holdout turun dari 161 menjadi 141.

## Output

Model final dilatih pada seluruh data latih.

- Model (model, imputer + scaler, daftar fitur): [pickle](../../output/knn/model.pkl), [JSON](../../output/knn/model.json); [submission](../../output/knn/submission.csv)

## Referensi

- Ferdian, E. (2026). *KNN*. Salindia IF3170 Inteligensi Artifisial, ITB.
- Elkan, C. (2001). [The Foundations of Cost-Sensitive Learning](https://ijcai.org/proceedings/2001/133).
