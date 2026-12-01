"""Reusable preprocessing pipeline for the phishing URL dataset.

The functions below mirror the steps in
``notebooks/phishing_url/01_EDA_Preprocessing.ipynb``.  A final notebook only
needs to import and call them, e.g.::

    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path.cwd() if (Path.cwd() / 'src').exists()
                           else Path.cwd().parent.parent))

    from src.preprocessing.phishing_preprocessing import (
        load_data, clean, scale, class_weights, feature_scores,
        select_features_cv, save_processed, save_evaluation,
    )

    train_raw, test_raw, train, test = load_data()
    X_train_clean, X_test_clean, y_train, id_train, id_test, imputer = clean(train, test)
    X_train_scaled, X_test_scaled, scaler = scale(X_train_clean, X_test_clean)
    weights = class_weights(y_train)
    scores = feature_scores(X_train_clean, y_train)
    cv = select_features_cv(train)
    save_processed(id_train, id_test, y_train, X_train_clean, X_test_clean,
                   X_train_scaled, X_test_scaled)
    save_evaluation(scores, cv['cv_results'], cv['val_metrics'])

Every transformation is fitted on training rows only; test rows are never used
for imputation, scaling, ranking or model selection.
"""

from __future__ import annotations

from functools import partial

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

try:
    from src.preprocessing import utils
except ModuleNotFoundError:  # when only ``src/`` is on sys.path
    from preprocessing import utils

TASK = 'phishing_url'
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
    utils.check_target(train, test, TARGET)


def describe(train: pd.DataFrame, test: pd.DataFrame) -> None:
    utils.print_dataset_overview(train, test, TARGET)
    utils.show(train.head())


def data_quality(train: pd.DataFrame, test: pd.DataFrame) -> tuple:
    """Return the quality table plus numeric/categorical predictor names."""
    quality = utils.data_quality_report(train, test, TARGET)
    features = train.drop(columns=TARGET)
    numeric = features.select_dtypes(include=np.number).columns.tolist()
    categorical = features.select_dtypes(exclude=np.number).columns.tolist()
    print('Numeric candidate columns:', len(numeric))
    print('Non-numeric feature columns:', categorical)
    return quality, numeric, categorical


def run_eda(train: pd.DataFrame, numeric_columns=None) -> pd.Series:
    """Reproduce the notebook EDA plots and return the skewness ranking."""
    numeric_columns = numeric_columns or train.drop(
        columns=TARGET
    ).select_dtypes(include=np.number).columns.tolist()
    utils.plot_target_distribution(train[TARGET])
    utils.plot_numeric_histograms(train, numeric_columns)
    categorical = train.drop(columns=TARGET).select_dtypes(
        include=['object', 'category', 'bool']
    ).columns.tolist()
    utils.describe_categories(train, categorical)
    utils.compare_numeric_by_target(
        train, train.select_dtypes(include=np.number).columns, TARGET
    )
    utils.plot_correlation_heatmap(train.select_dtypes(include=np.number), TARGET)
    return utils.summarize_skewness(train, TARGET)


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


def scale(X_train_clean: pd.DataFrame, X_test_clean: pd.DataFrame) -> tuple:
    """Standardize already-imputed numeric features."""
    return utils.standard_scale(X_train_clean, X_test_clean)


def class_weights(y_train: pd.Series) -> dict:
    """Training-only balanced class weights for models that support them."""
    classes = np.sort(y_train.unique())
    weights = compute_class_weight(
        class_weight='balanced', classes=classes, y=y_train
    )
    result = dict(zip(classes.tolist(), weights.tolist()))
    print('Class weights:', result)
    return result


def build_model_pipeline(k=None) -> Pipeline:
    """Imputer -> scaler -> optional SelectKBest -> logistic regression."""
    steps = [
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
    ]
    if k is not None:
        steps.append((
            'select',
            SelectKBest(
                score_func=partial(mutual_info_classif, random_state=RANDOM_STATE),
                k=k,
            ),
        ))
    steps.append((
        'model',
        LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    ))
    return Pipeline(steps)


def feature_scores(X_train_clean: pd.DataFrame, y_train: pd.Series) -> pd.Series:
    """Rank features by mutual information fitted on training rows."""
    return utils.rank_features(
        X_train_clean, y_train, mutual_info_classif,
        'mutual_information', random_state=RANDOM_STATE,
    )


def select_features_cv(train: pd.DataFrame) -> dict:
    """Compare k values with 5-fold stratified CV, then check validation once."""
    X = train.drop(columns=[TARGET, *ID_COLS], errors='ignore')
    y = train[TARGET].astype(int)
    X_fit, X_val, y_fit, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    cv_results, best_row, best_k = utils.compare_feature_counts(
        build_model_pipeline, X_fit, y_fit, cv,
        scoring={'f1': 'f1', 'accuracy': 'accuracy'},
        k_values=K_VALUES, primary_metric='f1',
    )
    print(f'Best k by 5-fold F1: {best_row["k"]} | F1={best_row["f1_mean"]:.3f}')

    val_metrics, final_pipeline, _ = utils.fit_and_evaluate(
        build_model_pipeline(best_k), X_fit, y_fit, X_val, y_val,
        metrics={'accuracy': accuracy_score, 'f1': f1_score},
    )
    selected = utils.selected_feature_names(
        final_pipeline, preprocessor_step='imputer'
    )
    return {
        'cv_results': cv_results,
        'best_k': best_k,
        'val_metrics': val_metrics,
        'final_pipeline': final_pipeline,
        'selected_features': selected,
    }


def save_processed(id_train, id_test, y_train, X_train_clean, X_test_clean,
                   X_train_scaled, X_test_scaled, project_root=None) -> None:
    utils.save_tables(paths(project_root)['processed'], {
        'id_train.csv': id_train,
        'id_test.csv': id_test,
        'y_train.csv': y_train,
        'X_train_clean.csv': X_train_clean,
        'X_test_clean.csv': X_test_clean,
        'X_train_scaled.csv': X_train_scaled,
        'X_test_scaled.csv': X_test_scaled,
    })


def save_evaluation(scores, cv_results, val_metrics, project_root=None) -> None:
    scores_frame = (
        scores.to_frame('mutual_information') if isinstance(scores, pd.Series) else scores
    )
    metrics_frame = (
        val_metrics.to_frame('validation') if isinstance(val_metrics, pd.Series) else val_metrics
    )
    utils.save_tables(paths(project_root)['evaluation'], {
        'phishing_feature_scores.csv': (scores_frame, True),
        'phishing_feature_selection_cv.csv': (cv_results, False),
        'phishing_validation_metrics.csv': (metrics_frame, True),
    })


def run_preprocessing(project_root=None, include_eda: bool = True,
                      save: bool = True) -> dict:
    """Run the complete notebook workflow and return every produced object."""
    train_raw, test_raw, train, test = load_data(project_root)
    validate_target(train, test)
    describe(train, test)
    quality, numeric, categorical = data_quality(train, test)
    skewness = run_eda(train, numeric) if include_eda else None

    (X_train_clean, X_test_clean, y_train, id_train, id_test,
     imputer) = clean(train, test)
    X_train_scaled, X_test_scaled, scaler = scale(X_train_clean, X_test_clean)
    weights = class_weights(y_train)
    scores = feature_scores(X_train_clean, y_train)
    cv = select_features_cv(train)

    if save:
        save_processed(id_train, id_test, y_train, X_train_clean, X_test_clean,
                       X_train_scaled, X_test_scaled, project_root)
        save_evaluation(scores, cv['cv_results'], cv['val_metrics'], project_root)

    return {
        'train_raw': train_raw, 'test_raw': test_raw,
        'train': train, 'test': test,
        'quality': quality, 'numeric_columns': numeric,
        'categorical_columns': categorical,
        'skewness': skewness,
        'X_train_clean': X_train_clean, 'X_test_clean': X_test_clean,
        'X_train_scaled': X_train_scaled, 'X_test_scaled': X_test_scaled,
        'y_train': y_train, 'id_train': id_train, 'id_test': id_test,
        'imputer': imputer, 'scaler': scaler, 'class_weights': weights,
        'feature_scores': scores,
        'cv_results': cv['cv_results'], 'best_k': cv['best_k'],
        'val_metrics': cv['val_metrics'], 'final_pipeline': cv['final_pipeline'],
        'selected_features': cv['selected_features'],
    }
