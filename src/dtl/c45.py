from __future__ import annotations

from dataclasses import dataclass, field
import math
import pickle
from pathlib import Path
from statistics import NormalDist

import numpy as np


EPS = 1e-12


def entropy(counts):
    # Entropy Shannon berdasarkan bobot tiap kelas
    counts = np.maximum(np.asarray(counts, dtype=float), 0)
    total = counts.sum(axis=-1, keepdims=True)
    p = np.divide(counts, total, out=np.zeros_like(counts), where=total > 0)
    logs = np.log2(p, out=np.zeros_like(p), where=p > 0)
    return -(p * logs).sum(axis=-1)


def weighted_entropy(branch_counts):
    mass = np.sum(branch_counts, axis=1)
    if mass.sum() == 0:
        return 0.0
    return np.average(entropy(branch_counts), weights=mass)


def information_gain(branch_counts, total):
    # Gain dikalikan proporsi bobot data yang tidak kosong (Quinlan, 1993)
    known = np.sum(branch_counts, axis=0)
    if total <= 0:
        return 0.0
    return known.sum() / total * (entropy(known) - weighted_entropy(branch_counts))


def split_information(branch_weights, total):
    unknown = max(0.0, total - np.sum(branch_weights))
    return entropy([*branch_weights, unknown])


def gain_ratio(gain, split_info):
    return gain / split_info if split_info > EPS else 0.0


@dataclass
class TreeNode:
    counts: np.ndarray
    feature: int | None = None
    threshold: float | None = None
    children: dict = field(default_factory=dict)
    priors: dict = field(default_factory=dict)


def _missing(value):
    return value is None or value != value or value == ''


class C45:
    def __init__(self, max_depth=None, min_samples_split=2, confidence_factor=0.25,
                 min_samples_leaf=2, min_information_gain=0.0, pruning=True,
                 mdl_correction=False, smoothing=0.0, class_weight=None,
                 decision_threshold=0.5, subtree_raising=False, feature_fraction=1.0):
        if max_depth is not None and (int(max_depth) != max_depth or max_depth < 0):
            raise ValueError('max_depth must be a nonnegative integer or None')
        if not (min_samples_split >= 2 and min_samples_leaf > 0 and min_information_gain >= 0):
            raise ValueError('invalid split limits')
        if not (0 < confidence_factor <= 0.5 and 0 <= decision_threshold <= 1):
            raise ValueError('invalid confidence factor or decision threshold')
        if not (0 < feature_fraction <= 1 and smoothing >= 0):
            raise ValueError('invalid feature fraction or smoothing')
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_information_gain = min_information_gain
        self.confidence_factor = confidence_factor
        self.pruning = pruning
        self.mdl_correction = mdl_correction
        self.smoothing = smoothing
        self.class_weight = class_weight
        self.decision_threshold = decision_threshold
        self.subtree_raising = subtree_raising
        self.feature_fraction = feature_fraction

    def _encode(self, X, fitting=False):
        if hasattr(X, 'columns') and list(X.columns) != self.feature_names_:
            raise ValueError('feature names or column order differ from training')
        if hasattr(X, 'to_numpy'):
            array = X.to_numpy()
            if array.dtype.kind == 'O':
                array = X.to_numpy(dtype=object, na_value=np.nan)
            X = array
        elif not isinstance(X, np.ndarray):
            X = np.asarray(X, dtype=object)
        if X.ndim != 2 or X.shape[1] != len(self.feature_types_):
            raise ValueError('expected a matrix with the training feature order')
        encoded = np.empty(X.shape, dtype=float, order='F')
        for j, kind in enumerate(self.feature_types_):
            col = X[:, j]
            if kind == 'numerical':
                if col.dtype.kind in 'OUS':
                    col = [np.nan if _missing(v) else v for v in col]
                encoded[:, j] = np.asarray(col, dtype=float)
                if np.isinf(encoded[:, j]).any():
                    raise ValueError('infinite numerical value')
            else:
                mapping = self.categories_[j]
                for i, value in enumerate(col):
                    if _missing(value):
                        encoded[i, j] = np.nan
                    elif fitting:
                        encoded[i, j] = mapping.setdefault(value, len(mapping))
                    else:
                        encoded[i, j] = mapping.get(value, np.nan)
        return encoded

    def fit(self, X, y, feature_types=None):
        y = np.asarray(y)
        if np.ndim(X) != 2 or y.ndim != 1 or len(X) != len(y) or len(y) == 0:
            raise ValueError('expected nonempty X and one label per row')
        if any(_missing(label) for label in y):
            raise ValueError('missing class label')
        n_features = np.shape(X)[1]
        self.feature_names_ = list(getattr(X, 'columns', range(n_features)))
        if feature_types is None:
            # Tipe fitur kategorikal yang dikodekan sebagai angka perlu ditentukan manual
            if hasattr(X, 'to_numpy'):
                columns = X.to_numpy(dtype=object, na_value=np.nan).T
            else:
                columns = np.asarray(X, dtype=object).T
            feature_types = []
            for column in columns:
                try:
                    np.asarray(column, dtype=float)
                    kind = 'numerical'
                except (TypeError, ValueError):
                    kind = 'categorical'
                feature_types.append(kind)
        self.feature_types_ = list(feature_types)
        if len(feature_types) != n_features or set(feature_types) - {'categorical', 'numerical'}:
            raise ValueError("specify 'categorical' or 'numerical' for each feature")
        self.categories_ = [{} for _ in feature_types]
        X = self._encode(X, fitting=True)
        self.classes_, labels = np.unique(y, return_inverse=True)
        self._n_classes = len(self.classes_)
        weights = np.ones(len(y))
        if self.class_weight:
            for label, weight in self.class_weight.items():
                if not np.isfinite(weight) or weight <= 0:
                    raise ValueError('class weights must be finite and positive')
                weights[y == label] = weight
        self._z = -NormalDist().inv_cdf(self.confidence_factor)
        features = list(range(n_features))
        if self.feature_fraction < 1:
            # Urutkan fitur berdasarkan information gain pada data training (Alazaidah et al., 2026)
            gains = np.zeros(n_features)
            for j in features:
                split = self._candidate(X[:, j], labels, weights, j)
                if split is not None:
                    gains[j] = split[0]
            keep = math.ceil(n_features * self.feature_fraction)
            features = sorted(np.argsort(-gains, kind='stable')[:keep].tolist())
        self.selected_features_ = features
        self.root_, _ = self._grow(X, labels, np.arange(len(y)), weights, features, 0)
        return self

    def _candidate(self, values, labels, weights, j):
        known = ~np.isnan(values)
        if not known.any():
            return None
        total = weights.sum()
        x, y, w = values[known], labels[known], weights[known]
        if x.min() == x.max():
            return None
        if self.feature_types_[j] == 'categorical':
            _, groups = np.unique(x, return_inverse=True)
            bins = groups * self._n_classes + y
            counts = np.bincount(bins, w, minlength=(groups.max() + 1) * self._n_classes)
            counts = counts.reshape(-1, self._n_classes)
            mass = counts.sum(axis=1)
            if np.sum(mass >= self.min_samples_leaf - EPS) < 2:
                return None
            gain = information_gain(counts, total)
            return gain, gain_ratio(gain, split_information(mass, total)), None
        # Hitung bobot kelas kumulatif agar setiap kandidat threshold tidak perlu memindai ulang data
        order = np.argsort(x, kind='stable')
        x, y, w = x[order], y[order], w[order]
        cuts = np.flatnonzero(x[:-1] != x[1:])
        n_possible = len(cuts)
        cumulative = np.empty((len(cuts), self._n_classes))
        counts = np.bincount(y, w, minlength=self._n_classes)
        for k in range(self._n_classes):
            cumulative[:, k] = np.cumsum(w * (y == k))[cuts]
        left = cumulative.sum(axis=1)
        known_mass = counts.sum()
        right = known_mass - left
        valid = (left >= self.min_samples_leaf - EPS) & (right >= self.min_samples_leaf - EPS)
        if not valid.any():
            return None
        conditional = left * entropy(cumulative) + right * entropy(counts - cumulative)
        gains = (known_mass * entropy(counts) - conditional) / total
        best = np.argmax(np.where(valid, gains, -np.inf))
        gain = gains[best]
        if self.mdl_correction:
            # Koreksi MDL berdasarkan jumlah kandidat threshold (Quinlan, 1996)
            gain -= math.log2(n_possible) / total
        cut = cuts[best]
        threshold = x[cut] / 2 + x[cut + 1] / 2
        if not x[cut] <= threshold < x[cut + 1]:
            threshold = x[cut]
        info = split_information([left[best], right[best]], total)
        return gain, gain_ratio(gain, info), float(threshold)

    def _partition(self, node, X, rows, weights, keys=None):
        values = X[rows, node.feature]
        known = ~np.isnan(values)
        if node.threshold is not None:
            branch = (values > node.threshold).astype(int)
            keys = (0, 1)
        else:
            branch = values
            if keys is None:
                keys = np.unique(values[known]).astype(int)
            else:
                known &= np.isin(branch, list(keys))
        missing = ~known
        known_mass = weights[known].sum()
        parts = {}
        for key in keys:
            mask = known & (branch == key)
            if known_mass > 0:
                prior = weights[mask].sum() / known_mass
            else:
                prior = node.priors[key]
            if prior <= 0:
                continue
            node.priors[key] = prior
            child_rows, child_w = rows[mask], weights[mask]
            # Bobot data kosong dibagi sesuai proporsi tiap cabang
            if missing.any():
                child_rows = np.concatenate((child_rows, rows[missing]))
                child_w = np.concatenate((child_w, weights[missing] * prior))
            parts[key] = child_rows, child_w
        node.priors = {key: node.priors[key] for key in parts}
        return parts

    def _grow(self, X, y, rows, weights, features, depth):
        counts = np.bincount(y[rows], weights, minlength=self._n_classes)
        node = TreeNode(counts)
        leaf_error = self._leaf_error(counts)
        if (np.count_nonzero(counts > EPS) < 2 or depth == self.max_depth
                or counts.sum() < max(self.min_samples_split, 2 * self.min_samples_leaf) - EPS):
            return node, leaf_error
        splits = []
        labels = y[rows]
        for j in features:
            result = self._candidate(X[rows, j], labels, weights, j)
            if result is not None and result[0] >= 0:
                splits.append((*result, j))
        if not splits:
            return node, leaf_error
        # Pilih gain ratio tertinggi dari kandidat dengan gain minimal rata-rata
        mean_gain = np.mean([s[0] for s in splits])
        eligible = [s for s in splits if s[0] + EPS >= mean_gain
                    and s[0] > max(EPS, self.min_information_gain)]
        if not eligible:
            return node, leaf_error
        _, _, node.threshold, node.feature = max(eligible, key=lambda s: s[1])
        remaining = features
        if node.threshold is None:
            remaining = [j for j in features if j != node.feature]
        error = 0.0
        for key, (r, w) in self._partition(node, X, rows, weights).items():
            node.children[key], child_error = self._grow(X, y, r, w, remaining, depth + 1)
            error += child_error
        if self.pruning:
            # Pruning berdasarkan estimasi kesalahan (Quinlan, 1993)
            if self.subtree_raising:
                largest = node.children[max(node.priors, key=node.priors.get)]
                if largest.children:
                    raised, raised_error = self._refit_subtree(largest, X, y, rows, weights)
                    if raised_error < leaf_error - 0.1 and raised_error <= error + 0.1:
                        return raised, raised_error
            if leaf_error <= error + 0.1:
                return TreeNode(counts), leaf_error
        return node, error

    def _refit_subtree(self, old, X, y, rows, weights):
        counts = np.bincount(y[rows], weights, minlength=self._n_classes)
        leaf_error = self._leaf_error(counts)
        if not old.children:
            return TreeNode(counts), leaf_error
        node = TreeNode(counts, old.feature, old.threshold, priors=old.priors.copy())
        parts = self._partition(node, X, rows, weights, old.children.keys())
        error = 0.0
        for key, (r, w) in parts.items():
            node.children[key], e = self._refit_subtree(old.children[key], X, y, r, w)
            error += e
        if leaf_error <= error + 0.1 or not parts:
            return TreeNode(counts), leaf_error
        if len(parts) == 1:
            return next(iter(node.children.values())), error
        return node, error

    def _leaf_error(self, counts):
        n = counts.sum()
        errors = n - counts.max()
        if n <= 0:
            return 0.0
        zero_bound = -n * math.expm1(math.log(self.confidence_factor) / n)
        if errors <= EPS:
            return zero_bound

        def upper(e):
            if e + 0.5 >= n:
                return n
            p = (e + 0.5) / n
            z = self._z
            return (n * p + z * z / 2 + z * math.sqrt(n * p * (1 - p) + z * z / 4)) / (1 + z * z / n)

        if errors < 1:
            return zero_bound + errors * (upper(1) - zero_bound)
        return upper(errors)

    def predict_proba(self, X):
        X = self._encode(X)
        out = np.zeros((len(X), self._n_classes))

        def visit(node, rows, mass):
            if not node.children:
                # Smoothing probabilitas daun, Laplace jika alpha = 1 (Provost & Domingos, 2003)
                counts = node.counts + self.smoothing
                out[rows] += mass[:, None] * (counts / counts.sum())
                return
            x = X[rows, node.feature]
            unknown = np.isnan(x)
            if node.threshold is None:
                branch = x
                unknown |= ~np.isin(x, list(node.children))
            else:
                branch = (x > node.threshold).astype(int)
            for key, child in node.children.items():
                take = (branch == key) | unknown
                if take.any():
                    factor = np.where(unknown[take], node.priors[key], 1.0)
                    visit(child, rows[take], mass[take] * factor)

        visit(self.root_, np.arange(len(X)), np.ones(len(X)))
        # Normalisasi untuk mengatasi selisih pembulatan
        return out / out.sum(axis=1, keepdims=True)

    def predict(self, X):
        p = self.predict_proba(X)
        if self._n_classes == 2:
            return self.classes_[(p[:, 1] >= self.decision_threshold).astype(int)]
        return self.classes_[np.argmax(p, axis=1)]

    def tree_size(self):
        queue = [(self.root_, 0)]
        leaves = depth = 0
        for node, level in queue:
            leaves += not node.children
            depth = max(depth, level)
            queue.extend((child, level + 1) for child in node.children.values())
        return len(queue), leaves, depth

    def save(self, path):
        Path(path).write_bytes(pickle.dumps(self, protocol=4))

    @classmethod
    def load(cls, path):
        with open(path, 'rb') as file:
            model = pickle.load(file)
        if not isinstance(model, cls):
            raise ValueError('expected a saved C45')
        return model

    def visualize_tree(self, feature_names=None, top_n=15, path=None):
        from .visualize import draw_tree
        return draw_tree(self, feature_names, top_n, path)
