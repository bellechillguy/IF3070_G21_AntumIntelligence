"""Reusable preprocessing pipeline for the player rating dataset.

The functions below mirror the steps in
``notebooks/player_rating/01_EDA_Preprocessing.ipynb``.  A final notebook only
needs to import and call them, e.g.::

    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path.cwd() if (Path.cwd() / 'src').exists()
                           else Path.cwd().parent.parent))

    from src.preprocessing.rating_preprocessing import (
        load_data, clean, feature_scores, select_features_cv,
        save_processed, save_evaluation,
    )

    train_raw, test_raw, train, test = load_data()
    (X_train_ready, X_test_ready, y_train, id_train, id_test,
     preprocessor, numeric, categorical) = clean(train, test)
    scores = feature_scores(X_train_ready, y_train)
    cv = select_features_cv(train, numeric, categorical)
    save_processed(id_train, id_test, y_train, X_train_ready, X_test_ready)
    save_evaluation(scores, cv['cv_results'], cv['val_metrics'])

Regression specifics: median/mode imputation, scaling and one-hot encoding are
fitted on training rows only, and feature-count selection is scored with R²/MAE.
"""

from __future__ import annotations

from functools import partial

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline

try:
    from src.preprocessing import utils
except ModuleNotFoundError:  # when only ``src/`` is on sys.path
    from preprocessing import utils

TASK = 'player_rating'
TARGET = 'target'
ID_COLS = ('id',)
RANDOM_STATE = utils.RANDOM_STATE
K_VALUES = (None, 40, 20, 10, 5)


def paths(project_root=None) -> dict:
    return utils.task_paths(TASK, project_root)


def load_data(project_root=None) -> tuple:
    """Load raw train/test CSVs and return mutable copies."""
    return utils.load_train_test(paths(project_root)['raw'], TARGET)


def validate_target(train: pd.DataFrame, test: pd.DataFrame) -> None:
    utils.check_target(train, test, TARGET, expect_numeric=True)


def describe(train: pd.DataFrame, test: pd.DataFrame) -> None:
    utils.print_dataset_overview(train, test, TARGET)


def data_quality(train: pd.DataFrame, test: pd.DataFrame) -> tuple:
    """Return the quality table plus numeric/categorical predictor names."""
    quality = utils.data_quality_report(train, test, TARGET)
    features = train.drop(columns=[TARGET, *ID_COLS], errors='ignore')
    numeric = features.select_dtypes(include=np.number).columns.tolist()
    categorical = features.select_dtypes(exclude=np.number).columns.tolist()
    print(f'Numeric features: {len(numeric)}, categorical features: {len(categorical)}')
    return quality, numeric, categorical


def run_eda(train: pd.DataFrame, numeric_columns=None, categorical_columns=None):
    """Reproduce the notebook EDA plots and return target-binned means."""
    features = train.drop(columns=[TARGET, *ID_COLS], errors='ignore')
    numeric = numeric_columns or features.select_dtypes(include=np.number).columns.tolist()
    categorical = categorical_columns or features.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    utils.plot_numeric_target(train[TARGET])
    utils.plot_numeric_histograms(train, numeric)
    utils.describe_categories(train, categorical)

    binned = train.copy()
    binned['_target_bin'] = pd.qcut(
        train[TARGET], q=min(5, train[TARGET].nunique()), duplicates='drop'
    )
    binned_means = binned.groupby('_target_bin', observed=True)[numeric[:10]].mean().T
    utils.show(binned_means)

    for col in categorical:
        if train[col].nunique(dropna=True) <= 20:
            utils.show(train.groupby(col, dropna=False)[TARGET].agg(
                ['count', 'mean']
            ).sort_values('count', ascending=False))

    utils.plot_correlation_heatmap(
        train[numeric + [TARGET]], TARGET, figsize=(16, 12)
    )
    utils.summarize_skewness(train, TARGET)
    return binned_means


def split_data(train: pd.DataFrame, test: pd.DataFrame) -> tuple:
    """Separate identifiers/target and detect numeric vs categorical features."""
    utils.check_target(train, test, TARGET, expect_numeric=True)
    X_train, X_test, y_train, id_train, id_test = utils.split_features_target(
        train, test, TARGET, ID_COLS
    )
    y_train = y_train.astype(float)
    numeric = X_train.select_dtypes(include=np.number).columns.tolist()
    categorical = X_train.select_dtypes(exclude=np.number).columns.tolist()
    print('Numeric features:', numeric)
    print('Categorical features:', categorical)
    return X_train, X_test, y_train, id_train, id_test, numeric, categorical


def transform_features(X_train: pd.DataFrame, X_test: pd.DataFrame,
                       numeric_features, categorical_features) -> tuple:
    """Fit the ColumnTransformer on training rows and return aligned tables."""
    preprocessor = utils.build_column_transformer(numeric_features, categorical_features)
    train_array = preprocessor.fit_transform(X_train)
    test_array = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out()
    X_train_ready = pd.DataFrame(train_array, columns=feature_names, index=X_train.index)
    X_test_ready = pd.DataFrame(test_array, columns=feature_names, index=X_test.index)
    print('Transformed train/test:', X_train_ready.shape, X_test_ready.shape)
    return X_train_ready, X_test_ready, preprocessor, feature_names


def clean(train: pd.DataFrame, test: pd.DataFrame) -> tuple:
    """Split, impute, scale and one-hot encode in one call."""
    (X_train, X_test, y_train, id_train, id_test,
     numeric, categorical) = split_data(train, test)
    X_train_ready, X_test_ready, preprocessor, feature_names = transform_features(
        X_train, X_test, numeric, categorical
    )
    return (X_train_ready, X_test_ready, y_train, id_train, id_test,
            preprocessor, numeric, categorical)


def build_model_pipeline(numeric_features, categorical_features,
                         k=None) -> Pipeline:
    """Preprocessor -> optional SelectKBest -> linear regression."""
    steps = [(
        'preprocessor',
        utils.build_column_transformer(numeric_features, categorical_features),
    )]
    if k is not None:
        steps.append(('select', SelectKBest(score_func=f_regression, k=k)))
    steps.append(('model', LinearRegression()))
    return Pipeline(steps)


def feature_scores(X_train_ready: pd.DataFrame, y_train: pd.Series) -> pd.Series:
    """Rank encoded features by univariate F-score on training rows."""
    return utils.rank_features(X_train_ready, y_train, f_regression, 'f_score')


def select_features_cv(train: pd.DataFrame, numeric_features,
                       categorical_features) -> dict:
    """Compare k values with 5-fold CV, then check validation once."""
    X = train.drop(columns=[TARGET, *ID_COLS], errors='ignore')
    y = train[TARGET].astype(float)
    X_fit, X_val, y_fit, y_val = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    cv_results, best_row, best_k = utils.compare_feature_counts(
        partial(build_model_pipeline, numeric_features, categorical_features),
        X_fit, y_fit, cv,
        scoring={'r2': 'r2', 'mae': 'neg_mean_absolute_error'},
        k_values=K_VALUES, primary_metric='r2',
        negated_metrics=('mae',),
    )
    print(f'Best k by 5-fold R2: {best_row["k"]} | R2={best_row["r2_mean"]:.3f}')

    val_metrics, final_pipeline, _ = utils.fit_and_evaluate(
        build_model_pipeline(numeric_features, categorical_features, best_k),
        X_fit, y_fit, X_val, y_val,
        metrics={'r2': r2_score, 'mae': mean_absolute_error},
    )
    selected = utils.selected_feature_names(final_pipeline)
    return {
        'cv_results': cv_results,
        'best_k': best_k,
        'val_metrics': val_metrics,
        'final_pipeline': final_pipeline,
        'selected_features': selected,
    }


def save_processed(id_train, id_test, y_train, X_train_ready,
                   X_test_ready, project_root=None) -> None:
    utils.save_tables(paths(project_root)['processed'], {
        'id_train.csv': id_train,
        'id_test.csv': id_test,
        'y_train.csv': y_train,
        'X_train_ready.csv': X_train_ready,
        'X_test_ready.csv': X_test_ready,
    })


def save_evaluation(scores, cv_results, val_metrics, project_root=None) -> None:
    scores_frame = (
        scores.to_frame('f_score') if isinstance(scores, pd.Series) else scores
    )
    metrics_frame = (
        val_metrics.to_frame('validation') if isinstance(val_metrics, pd.Series)
        else val_metrics
    )
    utils.save_tables(paths(project_root)['evaluation'], {
        'rating_feature_scores.csv': (scores_frame, True),
        'rating_feature_selection_cv.csv': (cv_results, False),
        'rating_validation_metrics.csv': (metrics_frame, True),
    })


def run_preprocessing(project_root=None, include_eda: bool = True,
                      save: bool = True) -> dict:
    """Run the complete notebook workflow and return every produced object."""
    train_raw, test_raw, train, test = load_data(project_root)
    validate_target(train, test)
    describe(train, test)
    quality, numeric, categorical = data_quality(train, test)
    binned_means = run_eda(train, numeric, categorical) if include_eda else None

    (X_train_ready, X_test_ready, y_train, id_train, id_test,
     preprocessor, numeric, categorical) = clean(train, test)
    scores = feature_scores(X_train_ready, y_train)
    cv = select_features_cv(train, numeric, categorical)

    if save:
        save_processed(id_train, id_test, y_train, X_train_ready,
                       X_test_ready, project_root)
        save_evaluation(scores, cv['cv_results'], cv['val_metrics'], project_root)

    return {
        'train_raw': train_raw, 'test_raw': test_raw,
        'train': train, 'test': test,
        'quality': quality, 'numeric_columns': numeric,
        'categorical_columns': categorical,
        'binned_means': binned_means,
        'X_train_ready': X_train_ready, 'X_test_ready': X_test_ready,
        'y_train': y_train, 'id_train': id_train, 'id_test': id_test,
        'preprocessor': preprocessor, 'feature_scores': scores,
        'cv_results': cv['cv_results'], 'best_k': cv['best_k'],
        'val_metrics': cv['val_metrics'], 'final_pipeline': cv['final_pipeline'],
        'selected_features': cv['selected_features'],
    }
