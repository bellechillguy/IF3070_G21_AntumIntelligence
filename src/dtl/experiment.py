# Jalankan dari root repository: python -m src.dtl.experiment
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier

from .c45 import C45
from .phishing import ROOT, SENTINELS, feature_types, prepare, profile, read_data


SEED = 42
OUT = ROOT / 'output' / 'dtl'
SUBMISSION = ROOT / 'output' / 'submission' / 'phishing_url' / 'c45.csv'
FP_COST = 1
FN_COST = 2
# Ambang teoretis untuk probabilitas terkalibrasi (Elkan, 2001)
BAYES_THRESHOLD = FP_COST / (FP_COST + FN_COST)
THRESHOLDS = (0.2, 0.25, 0.3, BAYES_THRESHOLD, 0.375, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8)
# Kaggle pake ROC-AUC dari probabilitas phishing
PRIMARY = 'roc_auc'


@dataclass(frozen=True)
class Config:
    max_depth: int | None = None
    min_samples_split: int = 2
    min_samples_leaf: int = 2
    confidence_factor: float = 0.25
    min_information_gain: float = 0.0
    pruning: bool = True
    mdl_correction: bool = False
    smoothing: float = 0.0
    feature_fraction: float = 1.0
    phishing_weight: float = 1.0
    engineered: bool | str = False
    subtree_raising: bool = False

    def model(self, threshold=0.5):
        params = asdict(self)
        params.pop('engineered')
        weight = params.pop('phishing_weight')
        return C45(**params, class_weight={1: weight}, decision_threshold=threshold)


def classification(y, p, threshold):
    positive = p >= threshold
    tp = int(np.sum((y == 1) & positive))
    fp = int(np.sum((y == 0) & positive))
    fn = int(np.sum((y == 1) & ~positive))
    tn = len(y) - tp - fp - fn
    return dict(
        tn=tn, fp=fp, fn=fn, tp=tp,
        cost=FP_COST * fp + FN_COST * fn,
        accuracy=(tp + tn) / len(y),
        precision=tp / max(1, tp + fp),
        recall=tp / max(1, tp + fn),
        f1=2 * tp / max(1, 2 * tp + fp + fn)
    )


def metrics(y, p, threshold=0.5):
    return dict(
        log_loss=log_loss(y, p),
        roc_auc=roc_auc_score(y, p),
        average_precision=average_precision_score(y, p),
        **classification(y, p, threshold)
    )


def fit_predict(config, x_train, y_train, x_val, alpha=None):
    start = perf_counter()
    if alpha is None:
        model = config.model().fit(x_train, y_train, feature_types(x_train))
        fit_time = perf_counter() - start
        start = perf_counter()
        p = model.predict_proba(x_val)[:, 1]
        predict_time = perf_counter() - start
        nodes, leaves, depth = model.tree_size()
    else:
        imputer = SimpleImputer(strategy='median', keep_empty_features=True)
        train_numeric = imputer.fit_transform(x_train)
        model = DecisionTreeClassifier(criterion='entropy', ccp_alpha=alpha, random_state=SEED)
        model.fit(train_numeric, y_train)
        fit_time = perf_counter() - start
        start = perf_counter()
        p = model.predict_proba(imputer.transform(x_val))[:, 1]
        predict_time = perf_counter() - start
        nodes, leaves, depth = model.tree_.node_count, model.get_n_leaves(), model.get_depth()
    return p, dict(fit_s=fit_time, predict_s=predict_time, nodes=nodes, leaves=leaves, depth=depth)


def split_indices(y):
    dev, holdout = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    folds = [(dev[a], dev[b]) for a, b in cv.split(dev, y[dev])]
    return dev, holdout, folds


STUDY_FILES = ('config.json', 'validation.csv', 'folds.csv', 'holdout.csv',
               'cost_thresholds.csv', 'split.csv')


def _study_key(train, primary):
    settings = (primary, SEED, THRESHOLDS, list(train.columns), list(map(str, train.dtypes)),
                np.__version__, pd.__version__, sklearn.__version__)
    digest = hashlib.sha256(json.dumps(settings).encode())
    digest.update(pd.util.hash_pandas_object(train, index=True).to_numpy().tobytes())
    for name in ('experiment.py', 'c45.py', 'phishing.py'):
        digest.update(Path(__file__).with_name(name).read_bytes())
    return digest.hexdigest()


def _file_hashes(directory):
    return {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
            for name in STUDY_FILES}


def run_study(train, out=OUT, primary=PRIMARY, *, reuse=False):
    if primary not in ('log_loss', 'roc_auc', 'average_precision'):
        raise ValueError('unsupported probability metric')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    key = _study_key(train, primary)
    manifest = out / 'study_manifest.json'
    if reuse and manifest.is_file():
        try:
            saved = json.loads(manifest.read_text())
            if saved['key'] == key and saved['files'] == _file_hashes(out):
                print('Memakai hasil tuning C4.5 yang tersimpan.')
                return json.loads((out / 'config.json').read_text())
        except (FileNotFoundError, ValueError, KeyError, TypeError):
            pass

    print('Menjalankan tuning C4.5.')
    # Tulis hasil setelah semua fold selesai agar run yang terputus bisa diulang
    with TemporaryDirectory(dir=out) as temp:
        work = Path(temp)
        result = _fit_study(train, work, primary)
        (work / manifest.name).write_text(json.dumps(
            {'key': key, 'files': _file_hashes(work)}, indent=2) + '\n')
        for name in (*STUDY_FILES, manifest.name):
            (work / name).replace(out / name)
    return result


def _fit_study(train, out, primary):
    y = train.target.to_numpy()
    dev, holdout, folds = split_indices(y)
    matrices = {mode: prepare(train, mode) for mode in [False, True]}
    base = Config()
    rows, fold_rows, cost_rows = [], [], []
    cache = {}

    def evaluate(cfg, phase, change, alpha=None):
        key = (cfg, alpha)
        if key not in cache:
            x = matrices[cfg.engineered]
            scores = []
            oof = np.full(len(y), np.nan)
            key_name = json.dumps(asdict(cfg), sort_keys=True)
            for fold, (fit, val) in enumerate(folds, start=1):
                p, stats = fit_predict(cfg, x.iloc[fit], y[fit], x.iloc[val], alpha)
                oof[val] = p
                values = dict(**metrics(y[val], p), **stats)
                scores.append(values)
                fold_rows.append(dict(config=key_name, alpha=alpha, fold=fold, **values))
            means = pd.DataFrame(scores).mean().to_dict()
            sd = float(np.std([score[primary] for score in scores]))
            sign = 1 if primary == 'log_loss' else -1
            # Penalti kecil untuk skor yang tidak stabil antar-fold
            rank = sign * means[primary] + 0.1 * sd
            threshold_costs = []
            for threshold in THRESHOLDS:
                result = classification(y[dev], oof[dev], threshold)
                cost_rows.append(dict(config=key_name, alpha=alpha, threshold=threshold, **result))
                threshold_costs.append((result['cost'], abs(threshold - BAYES_THRESHOLD), threshold))
            best_t = min(threshold_costs)[2]
            cache[key] = dict(**means, metric_sd=sd, selection_score=rank, cost_threshold=best_t)
        stats = cache[key]
        rows.append(dict(phase=phase, change=change, **asdict(cfg), ccp_alpha=alpha, **stats))
        return stats['selection_score']

    evaluate(base, 'baseline', 'C4.5')
    trials = dict(
        smoothing=[0.25, 1.0, 3.0, 8.0],
        mdl_correction=[True],
        engineered=[True],
        feature_fraction=[0.9, 0.75, 0.5, 0.25],
        phishing_weight=[1.25, 1.5, 2.0, 2.5, 3.0],
        subtree_raising=[True],
        max_depth=[8, 15, 24],
        min_samples_split=[8, 24],
        min_samples_leaf=[1, 5, 12],
        min_information_gain=[0.001, 0.01],
        pruning=[False],
        confidence_factor=[0.05, 0.15, 0.4]
    )
    best_single = {}
    for name, values in trials.items():
        choices = [base]
        for value in values:
            cfg = replace(base, **{name: value})
            evaluate(cfg, 'individual', name)
            choices.append(cfg)
        best_single[name] = min(choices, key=lambda c: cache[c, None]['selection_score'])

    current = base
    for name, candidate in best_single.items():
        if candidate == base:
            continue
        cfg = replace(current, **{name: getattr(candidate, name)})
        if evaluate(cfg, 'combined', name) < cache[current, None]['selection_score']:
            current = cfg

    def ablate(champion, phase):
        for name, default in asdict(base).items():
            if getattr(champion, name) != default:
                evaluate(replace(champion, **{name: default}), phase, name)

    ablate(current, 'ablation_combined')
    # Pencarian random di sekitar konfigurasi terbaik (Bergstra & Bengio, 2012)
    rng = np.random.default_rng(SEED)
    for i in range(12):
        cfg = replace(
            current,
            max_depth=int(rng.choice([10, 16, 24, 32])),
            min_samples_leaf=int(rng.choice([2, 4, 8, 12, 18])),
            min_samples_split=int(rng.choice([2, 12, 24])),
            smoothing=float(rng.choice([0.5, 1.0, 2.0, 4.0, 8.0])),
            confidence_factor=float(rng.choice([0.1, 0.25, 0.4])),
            pruning=bool(rng.choice([True, False]))
        )
        if not cfg.pruning:
            cfg = replace(cfg, subtree_raising=False, confidence_factor=base.confidence_factor)
        evaluate(cfg, 'final_tuning', f'trial {i + 1}')
    # Ulangi ablation selama masih ada perbaikan skor validasi
    while True:
        best = min((cfg for cfg, alpha in cache if alpha is None),
                   key=lambda c: cache[c, None]['selection_score'])
        ablate(best, 'ablation_final')
        if all(v['selection_score'] >= cache[best, None]['selection_score'] for v in cache.values()):
            break
    threshold = cache[best, None]['cost_threshold']
    evaluate(best, 'selected', 'C4.5')

    library = replace(base, engineered=best.engineered)
    alphas = [0.0, 0.0002, 0.0005, 0.001, 0.002, 0.004, 0.008, 0.016]
    alpha = min(alphas, key=lambda a: evaluate(library, 'sklearn', 'ccp_alpha', alpha=a))
    hold = []
    for name, cfg, a in [('baseline', base, None), ('optimized', best, None), ('sklearn', library, alpha)]:
        x = matrices[cfg.engineered]
        p, stats = fit_predict(cfg, x.iloc[dev], y[dev], x.iloc[holdout], a)
        for t in dict.fromkeys([0.5, BAYES_THRESHOLD, threshold] if name == 'optimized' else [0.5]):
            hold.append(dict(model=name, threshold=t, **metrics(y[holdout], p, t), **stats))

    pd.DataFrame(rows).to_csv(out / 'validation.csv', index=False)
    pd.DataFrame(fold_rows).to_csv(out / 'folds.csv', index=False)
    pd.DataFrame(cost_rows).to_csv(out / 'cost_thresholds.csv', index=False)
    pd.DataFrame(hold).to_csv(out / 'holdout.csv', index=False)
    assignments = pd.DataFrame({'id': train.id, 'partition': 'holdout'})
    for i, (_, v) in enumerate(folds, 1):
        assignments.loc[assignments.index[v], 'partition'] = f'cv_{i}'
    assignments.to_csv(out / 'split.csv', index=False)
    result = dict(config=asdict(best), decision_threshold=threshold, ccp_alpha=alpha,
                  seed=SEED, primary_metric=primary)
    (out / 'config.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def final_model(train, test, sample, result, out=OUT, model_path=None, submission_path=None):
    from matplotlib import pyplot as plt
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    model_path = Path(model_path) if model_path else ROOT / 'output' / 'models' / 'c45.pkl'
    model_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = Config(**result['config'])
    train_x = prepare(train, cfg.engineered)
    model = cfg.model(result['decision_threshold']).fit(train_x, train.target, feature_types(train_x))
    model.preprocessing_ = dict(
        engineered=cfg.engineered,
        raw_features=list(train.drop(columns=['id', 'target'])),
        sentinel_columns=SENTINELS.copy(),
        sentinel=-1,
        version=1
    )
    model.save(model_path)
    loaded = C45.load(model_path)
    x_test = prepare(test, loaded.preprocessing_['engineered'])
    p = loaded.predict_proba(x_test)
    np.testing.assert_array_equal(p, model.predict_proba(x_test))
    np.testing.assert_allclose(p.sum(axis=1), 1)
    positive = list(loaded.classes_).index(1)
    submission = sample.copy()
    submission['target'] = sample.id.map(pd.Series(p[:, positive], index=test.id))
    if not submission.target.between(0, 1).all():
        raise ValueError('invalid submission probability or missing ID')
    path = Path(submission_path) if submission_path else out / 'submission.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(path, index=False, float_format='%.17g', lineterminator='\n')
    fig = model.visualize_tree(top_n=15, path=out / 'tree.png')
    plt.close(fig)
    return model, hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == '__main__':
    train, test, sample = read_data()
    config = run_study(train)
    for name, frame in [('train', train), ('test', test)]:
        profile(frame).to_csv(OUT/f'profile_{name}.csv')
    tree, digest = final_model(train, test, sample, config, submission_path=SUBMISSION)
    print(config, tree.tree_size(), digest)
