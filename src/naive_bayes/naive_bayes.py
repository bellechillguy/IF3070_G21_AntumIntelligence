from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Union

import numpy as np

from src.utils.model_io import BaseModel

ArrayLike = Union[np.ndarray, "pd.DataFrame", list]  # noqa: F821
_LOG_2PI = np.log(2.0 * np.pi)


def _to_numpy(X) -> tuple[np.ndarray, Optional[List[str]]]:
    """Terima DataFrame / ndarray / list, kembalikan (array 2D, nama kolom/None)."""
    columns = None
    if hasattr(X, "columns") and hasattr(X, "to_numpy"):
        columns = [str(c) for c in X.columns]
        X = X.to_numpy()
    X = np.asarray(X)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    return X, columns


def _isnan(col: np.ndarray) -> np.ndarray:
    """Deteksi missing value untuk kolom numerik maupun object."""
    if col.dtype.kind in "fc":
        return np.isnan(col)
    if col.dtype.kind in "iub":
        return np.zeros(col.shape, dtype=bool)
    # object / string: None, NaN float, atau string kosong dianggap missing
    return np.array([v is None or (isinstance(v, float) and np.isnan(v)) or v == ""
                     for v in col], dtype=bool)


def _logsumexp(a: np.ndarray, axis: int = 1) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))).squeeze(axis)


class NaiveBayes(BaseModel):
    def __init__(self,
                 categorical_features: Union[str, Sequence, None] = "auto",
                 alpha: float = 1.0,
                 var_smoothing: float = 1e-9,
                 max_categories: int = 10,
                 priors: Optional[Sequence[float]] = None):
        self.categorical_features = categorical_features
        self.alpha = alpha
        self.var_smoothing = var_smoothing
        self.max_categories = max_categories
        self.priors = priors

    # ------------------------------------------------------------------ utils
    def get_params(self) -> Dict:
        return {"categorical_features": self.categorical_features, "alpha": self.alpha,
                "var_smoothing": self.var_smoothing, "max_categories": self.max_categories,
                "priors": self.priors}

    def set_params(self, **params) -> "NaiveBayes":
        for k, v in params.items():
            if k not in self.get_params():
                raise ValueError(f"Parameter tidak dikenal: {k}")
            setattr(self, k, v)
        return self

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in self.get_params().items())
        return f"{type(self).__name__}({args})"

    def _check_fitted(self):
        if not hasattr(self, "classes_"):
            raise RuntimeError("Model belum di-fit. Panggil fit(X, y) terlebih dahulu.")

    def _resolve_categorical(self, X: np.ndarray, columns: Optional[List[str]]) -> np.ndarray:
        n_features = X.shape[1]
        spec = self.categorical_features
        mask = np.zeros(n_features, dtype=bool)
        if spec is None:
            pass
        elif isinstance(spec, str) and spec == "auto":
            for j in range(n_features):
                col = X[:, j]
                if col.dtype.kind not in "fiub":
                    try:
                        col = col.astype(float)
                    except (TypeError, ValueError):
                        mask[j] = True  # string / object -> kategorikal
                        continue
                col = col.astype(float)
                vals = col[~np.isnan(col)]
                if vals.size and np.all(vals == np.round(vals)) \
                        and np.unique(vals).size <= self.max_categories:
                    mask[j] = True
        else:
            for item in spec:
                if isinstance(item, (str, np.str_)):
                    if columns is None:
                        raise ValueError("Nama kolom hanya bisa dipakai jika X berupa DataFrame")
                    mask[columns.index(str(item))] = True
                else:
                    mask[int(item)] = True
        return mask

    # -------------------------------------------------------------------- fit
    def fit(self, X: ArrayLike, y: ArrayLike) -> "NaiveBayes":
        X, columns = _to_numpy(X)
        y = np.asarray(y).ravel()
        if X.shape[0] != y.shape[0]:
            raise ValueError("Jumlah baris X dan y tidak sama")

        self.feature_names_in_ = columns
        self.n_features_in_ = X.shape[1]
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        n_classes = len(self.classes_)

        # ---- P(v_j): frekuensi kelas / total
        self.class_count_ = np.bincount(y_idx, minlength=n_classes).astype(float)
        if self.priors is not None:
            priors = np.asarray(self.priors, dtype=float)
            if priors.shape[0] != n_classes or not np.isclose(priors.sum(), 1.0):
                raise ValueError("priors harus sepanjang jumlah kelas dan berjumlah 1")
            self.class_prior_ = priors
        else:
            self.class_prior_ = self.class_count_ / self.class_count_.sum()
        self.class_log_prior_ = np.log(self.class_prior_)

        self.categorical_mask_ = self._resolve_categorical(X, columns)
        self.cat_idx_ = np.flatnonzero(self.categorical_mask_)
        self.num_idx_ = np.flatnonzero(~self.categorical_mask_)

        # ---- Fitur kategorikal: P(a_i = x | v_j) = (count(a_i = x, v_j) + alpha) / (N_j + alpha * K)
        #      K = banyak kategori yang terlihat saat training, N_j = banyak baris kelas j (non-missing).
        #      Nilai yang tidak pernah muncul saat training (unseen) diberi alpha / (N_j + alpha * K),
        #      yaitu probabilitas kategori dengan frekuensi 0.
        self.categories_: List[np.ndarray] = []
        self.category_count_: List[np.ndarray] = []      # shape (n_classes, K)
        self.feature_log_prob_: List[np.ndarray] = []    # shape (n_classes, K)
        self.unseen_log_prob_: List[np.ndarray] = []     # shape (n_classes,)
        for j in self.cat_idx_:
            col = X[:, j]
            valid = ~_isnan(col)
            cats = np.unique(col[valid])
            counts = np.zeros((n_classes, cats.size))
            pos = np.searchsorted(cats, col[valid])
            np.add.at(counts, (y_idx[valid], pos), 1.0)
            n_j = counts.sum(axis=1, keepdims=True)  # hanya baris non-missing
            denom = n_j + self.alpha * cats.size
            with np.errstate(divide="ignore"):
                log_prob = np.log(counts + self.alpha) - np.log(denom)
                unseen = np.log(np.full(n_classes, self.alpha)) - np.log(denom.ravel())
            self.categories_.append(cats)
            self.category_count_.append(counts)
            self.feature_log_prob_.append(log_prob)
            self.unseen_log_prob_.append(unseen)

        # ---- Fitur numerik: Gaussian per kelas, NaN diabaikan
        n_num = self.num_idx_.size
        self.theta_ = np.zeros((n_classes, n_num))   # mean
        self.var_ = np.zeros((n_classes, n_num))     # varians
        if n_num:
            Xn = X[:, self.num_idx_].astype(float)
            for c in range(n_classes):
                Xc = Xn[y_idx == c]
                cnt = np.sum(~np.isnan(Xc), axis=0)
                if np.any(cnt == 0):
                    raise ValueError("Ada fitur numerik yang seluruh nilainya NaN pada suatu kelas")
                mean = np.nansum(Xc, axis=0) / cnt
                self.theta_[c] = mean
                self.var_[c] = np.nansum((Xc - mean) ** 2, axis=0) / cnt
            all_var = np.nanvar(Xn, axis=0)
            self.epsilon_ = self.var_smoothing * (np.max(all_var) if all_var.size else 0.0)
            self.var_ += self.epsilon_
            # fitur dengan varians 0 total -> hindari pembagian dengan 0
            self.var_[self.var_ <= 0] = 1e-12
        return self

    # --------------------------------------------------------------- predict
    def _joint_log_likelihood(self, X: np.ndarray) -> np.ndarray:
        """log P(v_j) + sum_i log P(a_i | v_j)  -> shape (n_samples, n_classes)."""
        self._check_fitted()
        X, _ = _to_numpy(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"X harus memiliki {self.n_features_in_} fitur, diberikan {X.shape[1]}")
        n = X.shape[0]
        jll = np.tile(self.class_log_prior_, (n, 1))

        for k, j in enumerate(self.cat_idx_):
            col = X[:, j]
            missing = _isnan(col)
            cats = self.categories_[k]
            ll = np.zeros((n, len(self.classes_)))
            obs = ~missing
            if obs.any():
                vals = col[obs]
                pos = np.searchsorted(cats, vals)
                pos_clip = np.clip(pos, 0, cats.size - 1)
                known = (pos < cats.size) & (cats[pos_clip] == vals)
                lp = np.where(known[:, None],
                              self.feature_log_prob_[k][:, pos_clip].T,
                              self.unseen_log_prob_[k][None, :])
                ll[obs] = lp
            jll += ll  # baris missing bernilai 0 (marginalisasi)

        if self.num_idx_.size:
            Xn = X[:, self.num_idx_].astype(float)
            for c in range(len(self.classes_)):
                mu, var = self.theta_[c], self.var_[c]
                ll = -0.5 * (_LOG_2PI + np.log(var)) - 0.5 * (Xn - mu) ** 2 / var
                jll[:, c] += np.nansum(ll, axis=1)  # NaN -> dilewati
        return jll

    def predict_log_proba(self, X: ArrayLike) -> np.ndarray:
        jll = self._joint_log_likelihood(X)
        return jll - _logsumexp(jll, axis=1)[:, None]

    def predict_proba(self, X: ArrayLike) -> np.ndarray:
        """P(v_j | a_1..a_n) yang sudah dinormalisasi (jumlah per baris = 1)."""
        return np.exp(self.predict_log_proba(X))

    def predict(self, X: ArrayLike) -> np.ndarray:
        """v_NB = argmax_j P(v_j) * prod_i P(a_i | v_j)."""
        return self.classes_[np.argmax(self._joint_log_likelihood(X), axis=1)]

    def score(self, X: ArrayLike, y: ArrayLike) -> float:
        """Akurasi."""
        return float(np.mean(self.predict(X) == np.asarray(y).ravel()))

    # -------------------------------------------------------- cost-sensitive
    def predict_cost_sensitive(self, X: ArrayLike, cost_matrix: ArrayLike) -> np.ndarray:
        C = np.asarray(cost_matrix, dtype=float)
        k = len(self.classes_)
        if C.shape != (k, k):
            raise ValueError(f"cost_matrix harus berukuran ({k}, {k})")
        expected_cost = np.einsum("ni,ij->nj", self.predict_proba(X), C)
        return self.classes_[np.argmin(expected_cost, axis=1)]

    def predict_with_threshold(self, X: ArrayLike, threshold: float = 0.5,
                               positive_class=1) -> np.ndarray:
        """Khusus biner: prediksi positif jika P(positive | x) >= threshold."""
        pos = int(np.flatnonzero(self.classes_ == positive_class)[0])
        neg = 1 - pos
        p = self.predict_proba(X)[:, pos]
        return np.where(p >= threshold, self.classes_[pos], self.classes_[neg])

    # ------------------------------------------------------------- introspeksi
    def feature_summary(self) -> List[Dict]:
        """Ringkasan parameter yang dipelajari untuk tiap fitur (untuk laporan / visualisasi)."""
        self._check_fitted()
        names = self.feature_names_in_ or [f"x{j}" for j in range(self.n_features_in_)]
        out = []
        for k, j in enumerate(self.cat_idx_):
            out.append({"feature": names[j], "type": "categorical",
                        "categories": self.categories_[k].tolist(),
                        "prob": np.exp(self.feature_log_prob_[k]).round(4).tolist()})
        for k, j in enumerate(self.num_idx_):
            out.append({"feature": names[j], "type": "gaussian",
                        "mean": self.theta_[:, k].round(4).tolist(),
                        "var": self.var_[:, k].round(4).tolist()})
        return out


class GaussianNaiveBayes(NaiveBayes):
    """Semua fitur dimodelkan Gaussian (padanan sklearn.naive_bayes.GaussianNB)."""

    def __init__(self, var_smoothing: float = 1e-9, priors: Optional[Sequence[float]] = None):
        super().__init__(categorical_features=None, alpha=1.0,
                         var_smoothing=var_smoothing, priors=priors)

    def get_params(self) -> Dict:
        return {"var_smoothing": self.var_smoothing, "priors": self.priors}


class CategoricalNaiveBayes(NaiveBayes):
    """Semua fitur dianggap kategorikal (padanan sklearn.naive_bayes.CategoricalNB)."""

    def __init__(self, alpha: float = 1.0, priors: Optional[Sequence[float]] = None):
        super().__init__(categorical_features=None, alpha=alpha, priors=priors)

    def _resolve_categorical(self, X, columns):
        return np.ones(X.shape[1], dtype=bool)

    def get_params(self) -> Dict:
        return {"alpha": self.alpha, "priors": self.priors}
