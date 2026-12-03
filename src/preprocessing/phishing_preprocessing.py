"""Cleaning untuk dataset phishing URL.

Dipakai oleh ``notebook/klasifikasi/G21_Antum_Intelligence.ipynb``. Imputasi
di-fit hanya pada data latih; data uji hanya di-transform.
"""

from __future__ import annotations

import pandas as pd

try:
    from src.preprocessing import utils
except ModuleNotFoundError:  # when only ``src/`` is on sys.path
    from preprocessing import utils

TARGET = 'target'
ID_COLS = ('id',)


def clean(train: pd.DataFrame, test: pd.DataFrame) -> tuple:
    """Drop identifiers, coerce numeric predictors and median-impute."""
    utils.check_target(train, test, TARGET)
    X_train, X_test, y_train, id_train, id_test = utils.split_features_target(
        train, test, TARGET, ID_COLS
    )
    X_train, X_test = utils.ensure_numeric_features(X_train, X_test)
    X_train_clean, X_test_clean, imputer = utils.median_impute(X_train, X_test)
    print('Features after cleaning:', X_train_clean.shape[1])
    print('Remaining missing values:',
          int(X_train_clean.isna().sum().sum()), int(X_test_clean.isna().sum().sum()))
    return X_train_clean, X_test_clean, y_train, id_train, id_test, imputer
