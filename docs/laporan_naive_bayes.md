# Bagian Laporan — Naive Bayes (Anggota 4)

> Semua angka berasal dari `notebook/naive_bayes.ipynb` (SEED = 42) dan tersimpan di `output/naive_bayes/`.
> Gambar dirujuk dari folder `output/naive_bayes/`.

---

## 1. Implementasi Naive Bayes from scratch

### 1.1 Landasan teori

Naive Bayes adalah *probabilistic classifier* yang memilih kelas dengan posterior terbesar. Dengan asumsi bahwa
setiap atribut saling independen bila kelasnya diketahui, posterior dapat ditulis sebagai (salindia kuliah):

$$v_{NB} = \arg\max_{v_j \in V} P(v_j)\prod_i P(a_i \mid v_j)$$

Tahap *learning* menghitung frekuensi setiap kelas untuk memperoleh $P(v_j)$ dan frekuensi setiap nilai atribut
pada kelas tertentu untuk memperoleh $P(a_i \mid v_j)$. Tahap prediksi mengalikan probabilitas tersebut untuk setiap
kelas lalu memilih kelas dengan nilai terbesar.

Implementasi kami mengikuti rumus di atas dengan beberapa perluasan:

| Perluasan | Alasan | Rumus |
|---|---|---|
| Perhitungan di ruang log | Perkalian puluhan probabilitas kecil menyebabkan *underflow* | $\log P(v_j) + \sum_i \log P(a_i \mid v_j)$ |
| Laplace smoothing ($\alpha$) | Menghindari probabilitas 0 (mis. $P(\text{overcast}\mid\text{no}) = 0/5$ pada contoh salindia) yang membuat seluruh perkalian bernilai 0 | $P(a_i = x \mid v_j) = \dfrac{n_{x,j} + \alpha}{n_j + \alpha K_i}$ |
| Gaussian untuk fitur kontinu | Fitur numerik kontinu tidak bisa dihitung frekuensinya per nilai | $P(a_i \mid v_j) = \mathcal{N}(a_i;\ \mu_{ij}, \sigma^2_{ij})$ |
| Marginalisasi missing value | Fitur yang hilang tidak memberi bukti apa pun, sehingga dilewati (faktor 1) | NaN tidak dihitung saat training maupun prediksi |
| Normalisasi posterior | Agar `predict_proba` berjumlah 1 (dipakai pada ROC dan cost-sensitive) | *log-sum-exp* |

### 1.2 Struktur kode

| Berkas | Isi |
|---|---|
| `src/naive_bayes/naive_bayes.py` | `NaiveBayes` (mixed), `GaussianNaiveBayes`, `CategoricalNaiveBayes` |
| `src/naive_bayes/preprocessing.py` | `EqualFrequencyDiscretizer`, `stratified_kfold_indices`, `roc_auc` (from scratch), `cross_val_score`, `forward_feature_selection` |
| `src/naive_bayes/visualization.py` | Mutual information, conditional mutual information, `plot_naive_bayes_graph` (bonus) |
| `src/utils/model_io.py` | `BaseModel`, `save_model`, `load_model` (save/load untuk semua class) |
| `tests/test_naive_bayes.py` | 9 unit test (contoh salindia, kesamaan dengan sklearn, NaN, cost-sensitive, ROC-AUC, save/load) |

**Class `NaiveBayes(BaseModel)`**

| Method / atribut | Deskripsi |
|---|---|
| `__init__(categorical_features="auto", alpha=1.0, var_smoothing=1e-9, max_categories=10, priors=None)` | `categorical_features` bisa `"auto"` (fitur non-numerik atau numerik bulat dengan ≤ `max_categories` nilai unik), daftar indeks/nama kolom, atau `None` (semua Gaussian). |
| `fit(X, y)` | Menghitung `class_prior_`, tabel frekuensi `category_count_` dan `feature_log_prob_` untuk fitur kategorikal, serta `theta_` (mean) dan `var_` (varians) untuk fitur Gaussian. NaN diabaikan. |
| `_joint_log_likelihood(X)` | $\log P(v_j) + \sum_i \log P(a_i \mid v_j)$ untuk setiap baris dan kelas. Kategori yang tidak muncul saat training diberi probabilitas $\alpha/(n_j + \alpha K_i)$. |
| `predict_log_proba`, `predict_proba` | Posterior ternormalisasi (log-sum-exp). |
| `predict(X)` | $\arg\max_j$ dari joint log likelihood. |
| `predict_cost_sensitive(X, cost_matrix)` | Keputusan Bayes minimum risk, $\arg\min_j \sum_i P(i \mid x)\, C_{ij}$. |
| `predict_with_threshold(X, threshold, positive_class=1)` | Prediksi positif bila $P(\text{positif}\mid x) \ge$ threshold. |
| `score(X, y)` | Akurasi. |
| `feature_summary()` | Ringkasan parameter yang dipelajari per fitur. |
| `save(path)` / `load(path)` | Diwarisi dari `BaseModel`. |

`GaussianNaiveBayes` memaksa semua fitur Gaussian (padanan `sklearn.naive_bayes.GaussianNB`), sedangkan
`CategoricalNaiveBayes` memaksa semua fitur kategorikal (padanan `sklearn.naive_bayes.CategoricalNB`).

**Potongan source code inti — learning fitur kategorikal (frekuensi + Laplace smoothing):**

```python
for j in self.cat_idx_:
    col = X[:, j]
    valid = ~_isnan(col)                       # NaN tidak ikut dihitung
    cats = np.unique(col[valid])
    counts = np.zeros((n_classes, cats.size))
    pos = np.searchsorted(cats, col[valid])
    np.add.at(counts, (y_idx[valid], pos), 1.0)  # frekuensi (nilai, kelas)
    n_j = counts.sum(axis=1, keepdims=True)
    denom = n_j + self.alpha * cats.size
    log_prob = np.log(counts + self.alpha) - np.log(denom)   # log P(a_i = x | v_j)
```

**Potongan source code inti — prediksi fitur Gaussian dengan marginalisasi NaN:**

```python
for c in range(len(self.classes_)):
    mu, var = self.theta_[c], self.var_[c]
    ll = -0.5 * (_LOG_2PI + np.log(var)) - 0.5 * (Xn - mu) ** 2 / var
    jll[:, c] += np.nansum(ll, axis=1)          # fitur NaN dilewati
```

**Potongan source code inti — cost-sensitive (Bayes minimum risk):**

```python
expected_cost = self.predict_proba(X) @ C   # (n_sampel, n_kelas)
return self.classes_[np.argmin(expected_cost, axis=1)]
```

### 1.3 Verifikasi kebenaran

1. **Contoh Play Tennis pada salindia.** Dengan `CategoricalNaiveBayes(alpha=0)`, query
   ⟨Sunny, Cool, High, Strong⟩ menghasilkan $P(\text{yes})\prod P(a_i\mid\text{yes}) = 0.0053$ dan
   $P(\text{no})\prod P(a_i\mid\text{no}) = 0.0206$, sehingga prediksi **No**. Hasil ini sama persis dengan salindia.
2. **Kesamaan dengan scikit-learn.** Pada input identik, `GaussianNaiveBayes` dan `CategoricalNaiveBayes`
   menghasilkan **100% prediksi yang sama** dengan pustaka. Selisih probabilitas maksimum hanya $10^{-14}$ (Gaussian)
   dan $< 3\cdot10^{-5}$ (Categorical), yaitu sebatas pembulatan floating point (lihat Tabel 1).
3. **Unit test.** `python -m pytest tests -q` → 9 test lulus.

---

## 2. Preprocessing khusus Naive Bayes

Semua langkah di bawah di-*fit* hanya pada data train lalu diterapkan ke data validasi/test secara terpisah.
Data train dan test tidak pernah digabungkan.

| Langkah | Keputusan | Alasan |
|---|---|---|
| Split | Train 80% / validasi 20%, stratified, `random_state=42` | Split ini **sama persis** dengan yang dipakai pipeline preprocessing (Anggota 1) dan DTL (Anggota 2), sehingga hasil semua model dibandingkan pada 1605 baris holdout yang sama |
| Cleaning dasar | Fungsi `clean()` dari `src/preprocessing/phishing_preprocessing.py` (Anggota 1): drop `id`, validasi target, imputasi median yang di-fit pada train | Menyatukan pipeline kelompok; dipakai untuk representasi Gaussian dan sebagai pembanding imputasi |
| Duplikat | Tidak ada (0 baris) | — |
| Imbalance | Tidak ditangani (4027 phishing : 3994 legitimate) | Kelas sudah seimbang; prior NB menyesuaikan dengan sendirinya |
| Nilai `-1` pada `usia_domain` dan `durasi_registrasi_domain` | Dipertahankan | Menandai data WHOIS yang tidak tersedia, yang informatif untuk phishing; setelah diskretisasi otomatis menjadi bin tersendiri |
| Missing value (8 kolom, 233–949 NaN) | Model final: marginalisasi. Pembanding: imputasi median `clean()` dan NaN sebagai kategori sendiri | NB secara alami bisa melewati fitur yang hilang tanpa membuat nilai palsu |
| Fitur skewed (29 kolom) | `log1p` untuk representasi Gaussian | Mendekatkan distribusi ke normal |
| **Diskretisasi** | Equal-frequency binning, `n_bins = 80` (tuning) | Distribusi fitur nyata jauh dari Gaussian. Diskretisasi membuat NB mempelajari bentuk distribusi apa pun (Dougherty dkk., 1995; Yang & Webb, 2002) |
| **Seleksi fitur** | Sequential forward selection berbasis ROC-AUC 5-fold → **22 dari 81 fitur** | Fitur yang redundan melanggar asumsi independensi sehingga bukti yang sama terhitung berulang (Langley & Sage, 1994) |

**Metrik.** Leaderboard Kaggle menilai ROC-AUC dari probabilitas kelas phishing, sesuai catatan tim di
`src/dtl/experiment.py`. Karena itu tuning dan seleksi fitur memakai ROC-AUC *out-of-fold* (dihitung from scratch
dengan statistik Mann-Whitney, Hanley & McNeil, 1982). Akurasi tetap dilaporkan sebagai metrik pendukung.
Seleksi berbasis ROC-AUC memberi hasil lebih baik daripada seleksi berbasis akurasi pada kedua metrik:
holdout ROC-AUC 0.9802 vs 0.9764, akurasi 0.9321 vs 0.9227.

**Tuning** (5-fold CV pada train part, Categorical NB scratch, `nan_strategy='keep'`, α = 0.5):

| n_bins | 5 | 10 | 20 | 30 | 50 | 80 |
|---|---|---|---|---|---|---|
| CV ROC-AUC | 0.9570 | 0.9636 | 0.9653 | 0.9675 | 0.9685 | **0.9690** |
| CV accuracy | 0.8881 | 0.9001 | 0.9007 | 0.9002 | 0.9021 | 0.9015 |

Pengaruh α (0.5, 1, 2) dan cara penanganan NaN sangat kecil (< 0.001 ROC-AUC). Konfigurasi terbaik adalah
`n_bins=80`, `alpha=0.5`, `nan_strategy='keep'` (lihat `tuning_n_bins.png`). Kenaikan dari 50 ke 80 bin sudah
sangat kecil, sehingga menambah bin lagi kemungkinan tidak memberi manfaat berarti.

**Fitur terpilih (urutan penambahan):** indeks_google, lalu_lintas_web, jumlah_hyperlink, peringkat_halaman,
kata_terpanjang_path, jumlah_www, panjang_hostname, petunjuk_phishing, rasio_digit_host, jumlah_sama_dengan,
pengulangan_karakter, usia_domain, anchor_aman, domain_di_judul, kata_terpendek_mentah, jumlah_tanda_hubung,
jumlah_dan, domain_di_merek, layanan_pemendek, jumlah_garis_miring, catatan_dns, kata_terpendek_host.
ROC-AUC CV naik dari 0.8488 (1 fitur) menjadi 0.9830 (22 fitur), seperti terlihat pada `feature_selection_curve.png`.

---

## 3. Hasil dan analisis: from scratch vs scikit-learn

**Tabel 1.** Evaluasi pada data validasi (1605 baris). Setiap pasangan scratch–sklearn diberi input yang identik.

| Model | Implementasi | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Gaussian NB (log1p + imputasi median) | scratch | 0.7794 | 0.9094 | 0.6228 | 0.7393 | 0.9195 |
| Gaussian NB (log1p + imputasi median) | sklearn | 0.7794 | 0.9094 | 0.6228 | 0.7393 | 0.9195 |
| Mixed NB (NaN dimarginalkan) | scratch | 0.8280 | 0.9064 | 0.7333 | 0.8107 | 0.9310 |
| Categorical NB (semua fitur) | scratch | 0.8978 | 0.9105 | 0.8834 | 0.8967 | 0.9632 |
| Categorical NB (semua fitur) | sklearn | 0.8978 | 0.9105 | 0.8834 | 0.8967 | 0.9632 |
| Categorical NB (22 fitur, NaN = kategori) | scratch | 0.9333 | 0.9320 | 0.9355 | 0.9337 | 0.9802 |
| Categorical NB (22 fitur, NaN = kategori) | sklearn | 0.9333 | 0.9320 | 0.9355 | 0.9337 | 0.9802 |
| Categorical NB (22 fitur, imputasi median kelompok) | scratch | 0.9333 | 0.9320 | 0.9355 | 0.9337 | 0.9802 |
| **Model final** (22 fitur, NaN dimarginalkan) | scratch | **0.9321** | **0.9308** | **0.9342** | **0.9325** | **0.9802** |

Visualisasi: `comparison_metrics.png` (metrik per model) dan `confusion_roc.png` (confusion matrix dan ROC).

**Analisis**

1. **Implementasi scratch setara dengan pustaka.** Semua pasangan menghasilkan metrik identik hingga 4 desimal
   dan 100% prediksi yang sama, sehingga rumus *learning* dan prediksi sudah benar. Waktu training keduanya
   sama-sama di bawah 35 ms.
2. **Asumsi Gaussian adalah hambatan terbesar.** Gaussian NB memiliki precision tinggi (0.91) tetapi recall rendah
   (0.62): banyak situs phishing terlewat. Fitur seperti `lalu_lintas_web`, `usia_domain`, dan rasio-rasio hyperlink
   berdistribusi multimodal atau bertumpuk di nol, sehingga satu kurva normal per kelas tidak cocok, meskipun data
   sudah di-log. Memperlakukan fitur biner/diskret sebagai kategorikal (Mixed NB) menaikkan akurasi menjadi 0.828.
   Diskretisasi seluruh fitur menaikkannya lagi menjadi 0.898 (ROC-AUC 0.963).
3. **Seleksi fitur memberi kenaikan kedua.** Mengurangi fitur dari 81 menjadi 22 menaikkan ROC-AUC validasi
   0.963 → 0.980 dan akurasi +3.4 poin (0.898 → 0.932). Graf pada bagian 4 menunjukkan alasannya: banyak fitur
   saling bergantung kuat (mis. rasio hyperlink internal dan eksternal), sehingga NB tanpa seleksi menghitung bukti
   yang sama berkali-kali dan menjadi terlalu yakin.
4. **Penanganan missing value hampir tidak berpengaruh.** Marginalisasi, NaN sebagai kategori, dan imputasi median
   dari pipeline kelompok memberi ROC-AUC yang sama (0.9802) dan akurasi yang hanya berbeda 2 sampel
   (0.9321 vs 0.9333). Marginalisasi tetap dipakai pada model final karena tidak membuat nilai palsu dan tidak
   menambah parameter. Hasil ini juga menunjukkan bahwa NB kompatibel dengan preprocessing kelompok tanpa
   kehilangan performa.
5. **Perbandingan dengan model lain pada holdout yang sama.** C4.5 optimized (Anggota 2) mencapai ROC-AUC 0.9701
   dan akurasi 0.9290 pada holdout yang sama, sedangkan NB mencapai ROC-AUC 0.9802 dan akurasi 0.9321.
   Untuk leaderboard berbasis ROC-AUC, NB from scratch adalah kandidat submission yang kuat.
6. **Kesalahan seimbang.** Confusion matrix model final: TN = 743, FP = 56, FN = 53, TP = 753. Hal ini menjadi titik
   awal analisis cost-sensitive.

---

## 4. Bonus: graf hubungan antarfitur dan variabel kelas

Gambar `nb_graph_top16.png` (16 fitur dengan MI tertinggi) dan `nb_graph_selected.png` (22 fitur terpilih)
menampilkan struktur Bayesian network Naive Bayes: node `target` di tengah dengan panah ke setiap fitur.

- **Panah kelas → fitur**: tebal dan warnanya sebanding dengan *mutual information*
  $I(X_i;Y) = H(X_i) + H(Y) - H(X_i, Y)$, yang dihitung from scratch dari data terdiskretisasi.
- **Garis putus-putus oranye antarfitur**: pasangan dengan *conditional mutual information*
  $I(X_i;X_j\mid Y)$ terbesar. Pada NB sisi ini seharusnya tidak ada (asumsi independensi bersyarat). Sisi yang
  muncul adalah dependensi yang diabaikan model, yaitu ide yang mendasari Tree-Augmented Naive Bayes (Friedman dkk., 1997).
- Parameter `top_n` mengatur jumlah fitur yang digambar dan `cmi_top_k` mengatur jumlah sisi antarfitur.

**Temuan**

- Fitur paling informatif terhadap kelas: `indeks_google` (0.415 bit), `lalu_lintas_web` (0.300),
  `jumlah_hyperlink` (0.290), `peringkat_halaman` (0.270), dan `rasio_hyperlink_eksternal` (0.207). Ini sesuai intuisi: situs
  phishing berumur pendek, jarang terindeks Google, dan memiliki page rank rendah.
- Pelanggaran asumsi independensi terbesar ada pada `rasio_hyperlink_eksternal` – `rasio_hyperlink_internal`
  ($I = 3.42$ bit; keduanya hampir saling melengkapi), `usia_domain` – `durasi_registrasi_domain` (1.91 bit),
  dan kelompok fitur hyperlink (`jumlah_hyperlink`, `tautan_dalam_tag`).
- Forward selection secara otomatis **membuang pasangan yang sangat bergantung**: kedua rasio hyperlink,
  `durasi_registrasi_domain`, dan `tautan_dalam_tag` tidak dipilih karena informasinya sudah terwakili fitur lain.
  CMI terbesar turun dari 3.42 bit (top-16 MI) menjadi 1.15 bit (22 fitur terpilih, pasangan
  `jumlah_hyperlink` – `usia_domain`). Graf ini menjelaskan secara visual mengapa seleksi fitur menaikkan
  performa NB.
- Beberapa fitur terpilih memiliki MI sangat kecil (mis. `domain_di_merek`, `layanan_pemendek`, `catatan_dns`,
  < 0.01 bit). Fitur ini jarang bernilai non-nol tetapi sangat menentukan saat muncul, sehingga tetap
  memperbaiki peringkat probabilitas pada sebagian kecil sampel.

`class_conditional_top3.png` menampilkan $P(\text{bin}\mid\text{kelas})$ yang dipelajari untuk tiga fitur pertama
hasil seleksi.

---

## 5. Bonus: cost-sensitive classification (FP 2× lebih mahal dari FN)

Kelas positif adalah phishing (`target = 1`). *False Positive* berarti situs legitimate diblokir sebagai phishing,
sedangkan *False Negative* berarti situs phishing lolos. Mengikuti spesifikasi, $C_{FP} = 2$ dan $C_{FN} = 1$:

$$C = \begin{bmatrix} 0 & 2 \\ 1 & 0 \end{bmatrix} \quad (\text{baris = aktual, kolom = prediksi})$$

**Perubahan penanganan.** Karena NB menghasilkan posterior, keputusan tidak lagi memakai $\arg\max$ posterior,
tetapi meminimalkan *expected cost* (Elkan, 2001):

$$\hat y = \arg\min_j \sum_i P(i\mid x)\,C_{ij} \iff \text{phishing jika } P(1\mid x) > \frac{C_{FP}}{C_{FP} + C_{FN}} = \frac{2}{3}$$

Model tidak perlu dilatih ulang; hanya aturan keputusannya yang berubah (`predict_cost_sensitive`). Tiga strategi
dibandingkan pada data validasi:

| Strategi | Threshold | TP | FP | FN | TN | Total cost | Accuracy | Precision | Recall |
|---|---|---|---|---|---|---|---|---|---|
| Default (argmax posterior) | 0.50 | 753 | 56 | 53 | 743 | 165 | 0.9321 | 0.9308 | 0.9342 |
| **Bayes minimum risk** | 0.667 | 740 | **44** | 66 | 755 | **154** | 0.9315 | **0.9439** | 0.9181 |
| Threshold empiris (OOF train) | 0.71 | 738 | 44 | 68 | 755 | 156 | 0.9302 | 0.9437 | 0.9156 |

Visualisasi: `cost_sensitive.png` (kurva biaya vs threshold dan komposisi kesalahan).

**Analisis**

1. **Bayes minimum risk memberi biaya terendah (154 vs 165, turun 6.7%).** FP turun 21% (56 → 44) dengan imbalan
   FN naik (53 → 66). Precision naik dari 0.931 menjadi 0.944, sesuai tujuan bahwa model lebih berhati-hati sebelum
   menuduh sebuah situs phishing. Akurasi hampir tidak berubah (0.9321 → 0.9315).
2. **Penurunan biaya terbatas karena NB terlalu yakin.** Akibat asumsi independensi, 73.9% probabilitas validasi
   berada di bawah 0.01 atau di atas 0.99, dan hanya 25 sampel (1.6%) yang berada di rentang 0.5–0.667.
   Menggeser threshold hanya mengubah sedikit prediksi, sehingga kurva biaya pada `cost_sensitive.png` datar
   di rentang threshold yang lebar.
3. **Threshold empiris tidak lebih baik dari threshold teoretis.** Threshold yang meminimalkan biaya pada prediksi
   *out-of-fold* train (0.71) memberi biaya 156 pada validasi, sedikit di atas threshold teoretis 2/3 (154).
   Keduanya dekat, yang menunjukkan threshold 2/3 hasil penurunan matriks biaya sudah tepat. Threshold teoretis
   lebih stabil karena tidak bergantung pada noise sampel. Untuk hasil yang lebih baik, probabilitas NB dapat
   dikalibrasi terlebih dahulu (mis. Platt scaling atau isotonic regression).
4. **Alternatif setara.** Untuk kasus biner, aturan ini ekuivalen dengan mengubah prior menjadi
   $P'(1) \propto P(1)\cdot C_{FN}$ dan $P'(0) \propto P(0)\cdot C_{FP}$. Karena itu, pada NB cost-sensitivity dapat juga
   diterapkan lewat parameter `priors`.
5. **Tidak memengaruhi leaderboard.** ROC-AUC tidak bergantung pada threshold, jadi aturan cost-sensitive hanya
   mengubah label keputusan, bukan skor Kaggle.

File submission data test:
- `submission_naive_bayes.csv` — probabilitas P(phishing), untuk leaderboard ROC-AUC.
- `submission_naive_bayes_label.csv` — label argmax posterior (49.1% diprediksi phishing).
- `submission_naive_bayes_cost_sensitive.csv` — label Bayes minimum risk (47.6% diprediksi phishing).

---

## 6. Save dan load model

`src/utils/model_io.py` menyediakan penyimpanan model untuk **semua class** di repository:

- `BaseModel`: mixin yang memberi method `save(path)` dan classmethod `load(path)`. Class lain cukup ditulis
  `class DecisionTree(BaseModel): ...`.
- `save_model(obj, path)` / `load_model(path, expected_class=None)`: untuk objek apa pun, termasuk model
  scikit-learn atau *bundle* dict (discretizer + daftar fitur + model).
- Format dipilih dari ekstensi file. **`.pkl`**: pickle beserta metadata (class, versi format, waktu simpan).
  **`.json`**: serialisasi rekursif yang human-readable (ndarray, scalar NumPy, dict dengan key non-string, tuple,
  serta objek bersarang seperti node pohon DTL). Saat load JSON, hanya class dari package `src` yang boleh
  direkonstruksi agar file tidak bisa dipakai untuk mengimpor modul sembarang.

Pada notebook, model yang di-load ulang (pickle dan JSON) menghasilkan prediksi identik dengan model asli.
Bundle final `output/models/naive_bayes_final.{pkl,json}` dapat mereproduksi submission tanpa training ulang.

---

## 7. Kesimpulan bagian Naive Bayes

- Naive Bayes from scratch terbukti benar: hasilnya sama dengan contoh salindia dan identik dengan scikit-learn.
- Untuk dataset phishing, bentuk model likelihood jauh lebih menentukan daripada hyperparameter. Diskretisasi
  equal-frequency + Categorical NB (ROC-AUC 0.963) jauh mengungguli Gaussian NB (0.920).
- Forward selection berbasis ROC-AUC menaikkan performa validasi menjadi **ROC-AUC 0.9802, akurasi 0.9321,
  F1 0.9325** dengan hanya 22 fitur, karena mengurangi pelanggaran asumsi independensi yang terlihat jelas pada graf CMI.
- NB dapat memakai preprocessing kelompok (imputasi median Anggota 1) tanpa kehilangan performa.
- Pada skenario FP 2× lebih mahal, aturan Bayes minimum risk (threshold 2/3) menurunkan FP 21% dan total biaya
  dari 165 menjadi 154. Penurunannya terbatas oleh probabilitas NB yang kurang terkalibrasi.

**Saran:** kalibrasi probabilitas sebelum keputusan cost-sensitive; mencoba Tree-Augmented Naive Bayes yang
menambahkan sisi antarfitur dengan CMI terbesar (sisi yang divisualisasikan pada graf); serta diskretisasi supervised
berbasis entropi (Fayyad & Irani, 1993) sebagai pengganti equal-frequency.

---

## Referensi (bagian Naive Bayes)

1. Salindia kuliah IF3070 Dasar Inteligensi Artifisial, "KNN – Naïve Bayes", STEI ITB, 2026.
2. Mitchell, T. M. (1997). *Machine Learning*, Bab 6.9–6.10. McGraw-Hill.
3. Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval*, Bab 13. Cambridge University Press.
4. Han, J., Kamber, M., & Pei, J. (2011). *Data Mining: Concepts and Techniques* (3rd ed.), Bab 8.3. Morgan Kaufmann.
5. Dougherty, J., Kohavi, R., & Sahami, M. (1995). Supervised and Unsupervised Discretization of Continuous Features. *ICML*.
6. Yang, Y., & Webb, G. I. (2002). A Comparative Study of Discretization Methods for Naive-Bayes Classifiers. *PKAW*.
7. Langley, P., & Sage, S. (1994). Induction of Selective Bayesian Classifiers. *UAI*.
8. Friedman, N., Geiger, D., & Goldszmidt, M. (1997). Bayesian Network Classifiers. *Machine Learning*, 29, 131–163.
9. Cover, T. M., & Thomas, J. A. (2006). *Elements of Information Theory* (2nd ed.), Bab 2. Wiley.
10. Elkan, C. (2001). The Foundations of Cost-Sensitive Learning. *IJCAI*.
11. Hanley, J. A., & McNeil, B. J. (1982). The meaning and use of the area under a receiver operating characteristic (ROC) curve. *Radiology*, 143(1), 29–36.
12. Fayyad, U., & Irani, K. (1993). Multi-Interval Discretization of Continuous-Valued Attributes for Classification Learning. *IJCAI*.
13. scikit-learn developers. *Naive Bayes* — https://scikit-learn.org/stable/modules/naive_bayes.html
