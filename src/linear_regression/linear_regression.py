import pickle
from pathlib import Path

import numpy as np


# Linear regression: y = intercept + X @ coef
# Cost tanpa regularisasi : 1/(2n) * SSE
# penalty 'l1'            : ditambah alpha * sum(|coef|)
# penalty 'l2'            : ditambah alpha / 2 * sum(coef^2)
# Intercept tidak diregularisasi, fitur numerik harus distandardisasi lebih dulu
# solver 'gd' = batch gradient descent, 'normal' = normal equation (pembanding)
def linreg_fit(X, y, solver='gd', penalty=None, alpha=0.01, learning_rate=None,
               max_iter=100000, tol=1e-6):
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    if np.isnan(X).any() or np.isnan(y).any():
        raise ValueError('Data mengandung NaN, lakukan imputasi dulu.')
    if solver not in ('gd', 'normal') or penalty not in (None, 'l1', 'l2'):
        raise ValueError("solver harus 'gd'/'normal' dan penalty harus None/'l1'/'l2'.")
    if solver == 'normal' and penalty == 'l1':
        raise ValueError("L1 tidak punya solusi normal equation, gunakan solver 'gd'.")
    l1 = alpha if penalty == 'l1' else 0.0
    l2 = alpha if penalty == 'l2' else 0.0

    # Data dipusatkan, intercept dihitung di akhir sehingga tidak ikut diregularisasi
    x_mean, y_mean = X.mean(axis=0), y.mean()
    X, y = X - x_mean, y - y_mean

    if solver == 'gd':
        coef = linreg_gradient_descent(X, y, l1, l2, learning_rate, max_iter, tol)
    elif l2:
        # (X'X / n + alpha I) coef = X'y / n
        gram = X.T @ X / len(X) + l2 * np.eye(X.shape[1])
        coef = np.linalg.solve(gram, X.T @ y / len(X))
    else:
        # lstsq tetap stabil saat X'X singular (misalnya kolom one-hot)
        coef = np.linalg.lstsq(X, y, rcond=None)[0]

    intercept = y_mean - x_mean @ coef
    return coef, intercept


def linreg_gradient_descent(X, y, l1, l2, learning_rate, max_iter, tol):
    # Gradien = (X'X w - X'y) / n + alpha w, kedua matriks cukup dihitung sekali
    gram = X.T @ X / len(X)
    correlation = X.T @ y / len(X)
    # Learning rate default 1/L dan soft-thresholding untuk L1 mengacu pada:
    # Beck & Teboulle (2009), A Fast Iterative Shrinkage-Thresholding Algorithm
    # for Linear Inverse Problems, https://doi.org/10.1137/080716542
    if learning_rate is None:
        learning_rate = 1 / (np.linalg.eigvalsh(gram)[-1] + l2)

    weights = np.zeros(X.shape[1])
    for _ in range(max_iter):
        gradient = gram @ weights - correlation + l2 * weights
        updated = weights - learning_rate * gradient
        # Soft-thresholding, tidak berpengaruh jika l1 = 0
        updated = np.sign(updated) * np.maximum(np.abs(updated) - learning_rate * l1, 0)
        largest_change = np.abs(updated - weights).max()
        weights = updated
        # Berhenti jika perubahan bobot sudah sangat kecil
        if largest_change <= tol:
            break

    if not np.isfinite(weights).all():
        raise ValueError('Gradient descent divergen, kecilkan learning_rate.')
    return weights


def linreg_predict(X, coef, intercept):
    return np.asarray(X, dtype=float) @ coef + intercept


def linreg_save(path, model):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(model))


# Hanya muat file pickle yang dipercaya
def linreg_load(path):
    return pickle.loads(Path(path).read_bytes())
