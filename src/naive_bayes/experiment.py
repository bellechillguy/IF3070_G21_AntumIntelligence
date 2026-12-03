"""Validasi silang, ROC-AUC, dan forward feature selection untuk Naive Bayes."""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd


def stratified_kfold_indices(y: Sequence, n_splits: int = 5,
                             random_state: Optional[int] = 42) -> List[tuple]:
    """Kembalikan list (train_idx, val_idx) dengan proporsi kelas yang terjaga."""
    y = np.asarray(y)
    rng = np.random.default_rng(random_state)
    fold_of = np.empty(len(y), dtype=int)
    for cls in np.unique(y):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        fold_of[idx] = np.arange(idx.size) % n_splits
    all_idx = np.arange(len(y))
    return [(all_idx[fold_of != k], all_idx[fold_of == k]) for k in range(n_splits)]


def roc_auc(y_true: Sequence, score: Sequence) -> float:
    y = np.asarray(y_true).ravel()
    s = np.asarray(score, dtype=float).ravel()
    pos = y == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC-AUC butuh kedua kelas pada y_true")
    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    ranks = np.empty(len(s))
    i = 0
    while i < len(s):  # rank rata-rata untuk skor yang sama
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def cross_val_score(make_model: Callable, X: pd.DataFrame, y: Sequence,
                    folds: List[tuple], scoring="accuracy") -> float:
    y = np.asarray(y)
    if scoring == "roc_auc":
        oof = np.zeros(len(y))
        for tr, va in folds:
            model = make_model().fit(X.iloc[tr], y[tr])
            pos = int(np.flatnonzero(model.classes_ == 1)[0])
            oof[va] = model.predict_proba(X.iloc[va])[:, pos]
        return roc_auc(y, oof)
    scores = []
    for tr, va in folds:
        model = make_model().fit(X.iloc[tr], y[tr])
        pred = model.predict(X.iloc[va])
        scores.append(np.mean(pred == y[va]) if scoring == "accuracy" else scoring(y[va], pred))
    return float(np.mean(scores))


# Sequential forward selection dengan pendekatan wrapper: setiap kandidat fitur dinilai
# dari skor validasi silang model itu sendiri (Kohavi & John, 1997)
def forward_feature_selection(make_model: Callable, X: pd.DataFrame, y: Sequence,
                              n_splits: int = 5, random_state: int = 42,
                              tol: float = 1e-4, max_features: Optional[int] = None,
                              scoring="accuracy", verbose: bool = False,
                              score_subset: Optional[Callable] = None) -> tuple[List[str], List[Dict]]:
    folds = stratified_kfold_indices(y, n_splits, random_state)
    remaining = list(X.columns)
    selected: List[str] = []
    history: List[Dict] = []
    best = -np.inf
    limit = max_features or len(remaining)
    while remaining and len(selected) < limit:
        scores = []
        for c in remaining:
            columns = selected + [c]
            if score_subset is None:
                score = cross_val_score(make_model, X[columns], y, folds, scoring)
            else:
                score = score_subset(columns)
            scores.append((score, c))
        # tie-break deterministik: skor tertinggi, lalu urutan kolom asli
        score, feat = max(scores, key=lambda t: (t[0], -list(X.columns).index(t[1])))
        if score <= best + tol:
            break
        best = score
        selected.append(feat)
        remaining.remove(feat)
        history.append({"step": len(selected), "feature": feat, "cv_score": score})
        if verbose:
            print(f"[{len(selected):2d}] +{feat:<28s} CV {scoring} = {score:.4f}")
    return selected, history
