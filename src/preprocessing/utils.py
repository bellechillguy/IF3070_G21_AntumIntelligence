"""Shared helpers for the phishing URL and player rating preprocessing notebooks.

All plotting/printing helpers are safe to call from a plain Python script as
well as from a Jupyter notebook.  DataFrames are displayed with IPython's
``display`` when it is available and printed otherwise.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest
from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42


# --------------------------------------------------------------------------- #
# Paths and loading
# --------------------------------------------------------------------------- #

def resolve_project_root(start: str | Path | None = None) -> Path:
    """Return the repository root whether the caller runs from root or a subfolder."""
    start = Path.cwd() if start is None else Path(start)
    for candidate in [start, *start.parents]:
        if (candidate / 'data').exists() and (candidate / 'src').exists():
            return candidate
    return start


def task_paths(task_name: str, project_root: str | Path | None = None) -> dict:
    """Return raw/processed/evaluation directories for one task."""
    root = resolve_project_root(project_root)
    return {
        'project_root': root,
        'raw': root / 'data' / 'raw' / task_name,
        'processed': root / 'data' / 'processed' / task_name,
        'evaluation': root / 'output' / 'evaluation',
    }


def load_train_test(data_dir: str | Path, target: str = 'target') -> tuple:
    """Read the supplied CSVs without modifying them."""
    data_dir = Path(data_dir)
    train_raw = pd.read_csv(data_dir / 'train.csv')
    test_raw = pd.read_csv(data_dir / 'test.csv')
    train, test = train_raw.copy(), test_raw.copy()
    print('Train:', train.shape, ' Test:', test.shape)
    print('Test target present:', target in test.columns)
    return train_raw, test_raw, train, test


def check_target(train: pd.DataFrame, test: pd.DataFrame | None,
                 target: str = 'target', expect_numeric: bool = False) -> None:
    """Fail visibly when the target is missing, unusable, or leaked into test."""
    if target not in train.columns:
        raise ValueError(f'Missing target column: {target}')
    if train[target].isna().any():
        raise ValueError('Training target contains missing values; resolve them before fitting.')
    if test is not None and target in test.columns:
        raise ValueError('Test data must not contain the target column.')
    if expect_numeric and not pd.api.types.is_numeric_dtype(train[target]):
        raise TypeError(f'Target {target!r} must be numeric for a regression task.')


# --------------------------------------------------------------------------- #
# Display helpers
# --------------------------------------------------------------------------- #

def show(obj) -> None:
    """Pretty-print in Jupyter, fall back to ``print`` outside Jupyter."""
    try:
        from IPython.display import display
    except ImportError:
        print(obj)
    else:
        display(obj)


def print_dataset_overview(train: pd.DataFrame, test: pd.DataFrame,
                           target: str = 'target') -> None:
    """Print shapes, feature types and a transposed describe table."""
    print(f'Train: {train.shape[0]:,} rows x {train.shape[1]:,} columns')
    print(f'Test:  {test.shape[0]:,} rows x {test.shape[1]:,} columns')
    features = train.drop(columns=target, errors='ignore')
    numeric = features.select_dtypes(include=np.number).columns.tolist()
    categorical = features.select_dtypes(exclude=np.number).columns.tolist()
    print(f'Features: {len(features.columns)} '
          f'(numeric: {len(numeric)}, categorical: {len(categorical)})')
    show(train.dtypes.value_counts().rename_axis('dtype').to_frame('columns'))
    show(features.describe(include='all').T)


def data_quality_report(train: pd.DataFrame, test: pd.DataFrame,
                        target: str = 'target') -> pd.DataFrame:
    """Report dtypes, missingness, uniqueness and exact duplicates."""
    feature_cols = train.columns.drop(target, errors='ignore')
    test_features = test.reindex(columns=feature_cols)
    quality = pd.DataFrame({
        'train_dtype': train[feature_cols].dtypes.astype(str),
        'train_missing': train[feature_cols].isna().sum(),
        'test_dtype': test_features.dtypes.astype(str),
        'test_missing': test_features.isna().sum(),
        'unique': train[feature_cols].nunique(dropna=False),
    })
    show(quality)
    print('Duplicate train rows:', int(train.duplicated().sum()))
    print('Duplicate test rows:', int(test.duplicated().sum()))
    if target in train.columns:
        print('Target missing:', int(train[target].isna().sum()))
        show(train[target].describe().to_frame())
    return quality


# --------------------------------------------------------------------------- #
# EDA helpers
# --------------------------------------------------------------------------- #

def plot_target_distribution(series: pd.Series, title: str = 'Target distribution'):
    ax = series.value_counts(dropna=False).sort_index().plot.bar(rot=0)
    ax.set(title=title, xlabel='Target', ylabel='Rows')
    plt.tight_layout()
    plt.show()
    show(series.value_counts(normalize=True, dropna=False).rename('proportion').to_frame())
    return ax


def plot_numeric_target(series: pd.Series, bins: int = 30,
                        title: str = 'Target distribution'):
    ax = series.hist(bins=bins, figsize=(8, 4))
    ax.set(title=title, xlabel=series.name or 'target', ylabel='Rows')
    plt.tight_layout()
    plt.show()
    show(series.describe().to_frame())
    return ax


def plot_numeric_histograms(frame: pd.DataFrame, columns,
                            max_cols: int = 16, bins: int = 30):
    columns = [c for c in columns if c in frame.columns][:max_cols]
    if columns:
        frame[columns].hist(figsize=(16, 12), bins=bins)
        plt.tight_layout()
        plt.show()
    return columns


def describe_categories(frame: pd.DataFrame, columns, n: int = 12) -> None:
    for col in columns:
        if col in frame.columns:
            print(f'\n{col}: {frame[col].nunique(dropna=False)} unique values')
            show(frame[col].value_counts(dropna=False).head(n).to_frame('jumlah'))


def compare_numeric_by_target(frame: pd.DataFrame, numeric_columns,
                              target: str = 'target', top: int = 20) -> pd.DataFrame:
    columns = [c for c in numeric_columns if c in frame.columns and c != target]
    if not columns:
        return pd.DataFrame()
    means = frame.groupby(target)[columns].mean().T
    show(means.head(top))
    means.head(top).plot(kind='bar', figsize=(14, 5))
    plt.tight_layout()
    plt.show()
    return means


def plot_correlation_heatmap(frame: pd.DataFrame, target: str | None = None,
                             figsize: tuple = (16, 12)) -> pd.DataFrame:
    numeric = frame.select_dtypes(include=np.number)
    corr = numeric.corr(numeric_only=True)
    plt.figure(figsize=figsize)
    plt.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1, aspect='auto')
    plt.colorbar()
    plt.title('Numeric feature correlation')
    plt.tight_layout()
    plt.show()
    return corr


def summarize_skewness(frame: pd.DataFrame, target: str | None = None,
                       top: int = 20) -> pd.Series:
    numeric = frame.select_dtypes(include=np.number).drop(
        columns=[target] if target in frame.columns else [], errors='ignore'
    )
    skewness = numeric.skew().sort_values(key=lambda s: s.abs(), ascending=False)
    show(skewness.head(top).rename('skewness').to_frame())
    show(numeric.describe(percentiles=[.01, .25, .5, .75, .99]).T.head(top))
    return skewness


# --------------------------------------------------------------------------- #
# Cleaning and transformation
# --------------------------------------------------------------------------- #

def split_features_target(train: pd.DataFrame, test: pd.DataFrame,
                          target: str = 'target',
                          id_cols=()) -> tuple:
    """Align train/test predictors and keep identifiers out of the model matrix."""
    id_cols = [c for c in id_cols if c in train.columns]
    y_train = train[target].copy()
    X_train = train.drop(columns=[target, *id_cols])
    X_test = test.drop(columns=id_cols, errors='ignore').reindex(columns=X_train.columns)
    id_train = train[id_cols].copy() if id_cols else pd.Series(
        train.index, index=train.index, name='row_id'
    )
    id_test = test[id_cols].copy() if id_cols else pd.Series(
        test.index, index=test.index, name='row_id'
    )
    return X_train, X_test, y_train, id_train, id_test


def ensure_numeric_features(X_train: pd.DataFrame, X_test: pd.DataFrame) -> tuple:
    """Coerce numeric predictors and reject categorical columns explicitly."""
    X_train, X_test = X_train.copy(), X_test.reindex(columns=X_train.columns).copy()
    for col in X_train.columns:
        if not pd.api.types.is_numeric_dtype(X_train[col]):
            raise TypeError(f'Categorical feature needs encoding before modeling: {col}')
        X_train[col] = pd.to_numeric(X_train[col], errors='coerce')
        X_test[col] = pd.to_numeric(X_test[col], errors='coerce')
    return X_train, X_test


def median_impute(X_train: pd.DataFrame, X_test: pd.DataFrame) -> tuple:
    """Fit a median imputer on training rows only."""
    imputer = SimpleImputer(strategy='median')
    train_clean = pd.DataFrame(
        imputer.fit_transform(X_train), columns=X_train.columns, index=X_train.index
    )
    test_clean = pd.DataFrame(
        imputer.transform(X_test), columns=X_test.columns, index=X_test.index
    )
    print('Imputed missing values:',
          int(X_train.isna().sum().sum()), int(X_test.isna().sum().sum()))
    return train_clean, test_clean, imputer


def standard_scale(X_train: pd.DataFrame, X_test: pd.DataFrame) -> tuple:
    """Fit a standard scaler on training rows only."""
    scaler = StandardScaler()
    train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index
    )
    test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=X_test.columns, index=X_test.index
    )
    return train_scaled, test_scaled, scaler


def build_column_transformer(numeric_features, categorical_features):
    """Return a fresh ColumnTransformer with numeric and categorical branches."""
    from sklearn.compose import ColumnTransformer

    transformers = []
    if numeric_features:
        transformers.append((
            'numeric',
            Pipeline([
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', StandardScaler()),
            ]),
            numeric_features,
        ))
    if categorical_features:
        from sklearn.preprocessing import OneHotEncoder
        transformers.append((
            'categorical',
            Pipeline([
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
            ]),
            categorical_features,
        ))
    return ColumnTransformer(transformers=transformers, remainder='drop')


# --------------------------------------------------------------------------- #
# Feature selection and validation
# --------------------------------------------------------------------------- #

def rank_features(X: pd.DataFrame, y: pd.Series, score_func, score_column: str,
                  random_state: int | None = None):
    """Fit SelectKBest(k='all') on training data and display a ranked table."""
    func = partial(score_func, random_state=random_state) if random_state is not None else score_func
    selector = SelectKBest(score_func=func, k='all')
    selector.fit(X, y)
    scores = pd.Series(selector.scores_, index=X.columns).sort_values(ascending=False)
    show(scores.to_frame(score_column))
    return scores


def compare_feature_counts(build_pipeline, X: pd.DataFrame, y: pd.Series,
                           cv, scoring: dict, k_values, primary_metric: str,
                           negated_metrics=()) -> tuple:
    """Cross-validate several SelectKBest sizes; return table, best row and best k."""
    rows = []
    for k in k_values:
        scores = cross_validate(
            build_pipeline(k), X, y, cv=cv, scoring=scoring, n_jobs=-1
        )
        row = {'k': 'all' if k is None else k}
        for name in scoring:
            values = scores[f'test_{name}']
            if name in negated_metrics:
                values = -values  # sklearn reports negated error metrics
            row[f'{name}_mean'] = values.mean()
            row[f'{name}_std'] = values.std()
        rows.append(row)

    results = pd.DataFrame(rows)
    show(results.round(3))
    best_row = results.loc[results[f'{primary_metric}_mean'].idxmax()]
    best_k = None if best_row['k'] == 'all' else int(best_row['k'])
    return results, best_row, best_k


def fit_and_evaluate(estimator, X_fit, y_fit, X_val, y_val,
                     metrics: dict) -> tuple:
    """Fit on the training split and evaluate once on the held-out split."""
    estimator.fit(X_fit, y_fit)
    predictions = estimator.predict(X_val)
    metrics_frame = pd.Series(
        {name: fn(y_val, predictions) for name, fn in metrics.items()},
        name='validation',
    ).to_frame()
    show(metrics_frame.round(3))
    return metrics_frame, estimator, predictions


def selected_feature_names(pipeline, preprocessor_step: str = 'preprocessor',
                           select_step: str = 'select'):
    """Display and return the columns kept by a fitted SelectKBest step."""
    if select_step not in pipeline.named_steps:
        print('All features kept; no reduced set to list.')
        return None
    names = pipeline.named_steps[preprocessor_step].get_feature_names_out()
    support = pipeline.named_steps[select_step].get_support()
    selected = names[support]
    print(f'Selected {len(selected)} of {len(names)} features')
    show(pd.Series(selected, name='selected_feature').to_frame())
    return selected


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #

def save_tables(directory: str | Path, tables: dict) -> Path:
    """Write CSV tables to ``directory``; values may be (frame, keep_index)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for filename, value in tables.items():
        frame, keep_index = value if isinstance(value, tuple) else (value, False)
        frame.to_csv(directory / filename, index=keep_index)
    print(f'Tables written to: {directory}')
    return directory
