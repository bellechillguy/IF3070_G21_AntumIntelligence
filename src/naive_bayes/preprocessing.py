"""Diskretisasi equal-frequency untuk Categorical Naive Bayes."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from src.utils.model_io import BaseModel


# Diskretisasi equal-frequency (unsupervised) agar fitur numerik bisa dipakai
# Categorical Naive Bayes (Dougherty, Kohavi, & Sahami, 1995)
class EqualFrequencyDiscretizer(BaseModel):

    def __init__(self, n_bins: int = 20, nan_strategy: str = "keep"):
        if nan_strategy not in ("keep", "category"):
            raise ValueError("nan_strategy harus 'keep' atau 'category'")
        self.n_bins = n_bins
        self.nan_strategy = nan_strategy

    def fit(self, X: pd.DataFrame, y=None) -> "EqualFrequencyDiscretizer":
        X = pd.DataFrame(X)
        self.columns_: List[str] = list(X.columns)
        self.edges_: Dict[str, np.ndarray] = {}
        self.n_categories_: Dict[str, int] = {}
        for c in self.columns_:
            a = X[c].to_numpy(dtype=float)
            a = a[~np.isnan(a)]
            uniq = np.unique(a)
            if uniq.size <= self.n_bins:
                edges = uniq[1:]  # setiap nilai unik = satu kategori
            else:
                qs = np.linspace(0, 1, self.n_bins + 1)[1:-1]
                edges = np.unique(np.quantile(a, qs))
            self.edges_[c] = edges
            k = edges.size + 1
            self.n_categories_[c] = k + (1 if self.nan_strategy == "category" else 0)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not hasattr(self, "edges_"):
            raise RuntimeError("Discretizer belum di-fit")
        X = pd.DataFrame(X)
        out = {}
        for c in self.columns_:
            a = X[c].to_numpy(dtype=float)
            edges = self.edges_[c]
            idx = np.searchsorted(edges, a, side="right").astype(float)
            nan = np.isnan(a)
            idx[nan] = edges.size + 1 if self.nan_strategy == "category" else np.nan
            out[c] = idx
        res = pd.DataFrame(out, index=X.index)
        if self.nan_strategy == "category":
            res = res.astype(int)
        return res

    def fit_transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        return self.fit(X).transform(X)

    def min_categories(self, columns: Optional[Sequence[str]] = None) -> np.ndarray:
        """Jumlah kategori per kolom (untuk parameter min_categories sklearn CategoricalNB)."""
        cols = self.columns_ if columns is None else list(columns)
        return np.array([self.n_categories_[c] for c in cols])
