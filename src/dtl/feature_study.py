"""Uji tiap fitur turunan pada split pengembangan yang sama dengan submission awal."""
import json
from dataclasses import asdict, replace

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .experiment import OUT, Config, final_model, split_indices
from .phishing import feature_types, prepare, read_data


def run():
    train, test, sample = read_data()
    previous = json.loads((OUT / 'config.json').read_text())
    base = Config(**previous['config'])
    y = train.target.to_numpy()
    dev, _, folds = split_indices(y)
    raw = prepare(train)
    derived = prepare(train, True).columns.difference(raw.columns).tolist()
    out = OUT / 'feature_study'
    out.mkdir(exist_ok=True)
    records = []

    def evaluate(feature, fraction, seed, splits):
        x = prepare(train, feature)
        config = replace(base, engineered=feature, feature_fraction=fraction)
        scores = []
        for fold, (a, b) in enumerate(splits, 1):
            model = config.model().fit(x.iloc[a], y[a], feature_types(x))
            score = roc_auc_score(y[b], model.predict_proba(x.iloc[b])[:, 1])
            nodes = [model.root_]
            used = 0
            for node in nodes:
                if node.children:
                    used += x.columns[node.feature] == feature
                    nodes.extend(node.children.values())
            scores.append(score)
            records.append(dict(seed=seed, fold=fold, feature=feature or 'original',
                                fraction=fraction, roc_auc=score, splits_using_feature=used))
        return np.array(scores)

    reference = (False, base.feature_fraction)
    scores = {}
    for feature in [False, *derived]:
        for fraction in (.25, .5, 1.0):
            scores[feature, fraction] = evaluate(feature, fraction, 42, folds)

    # Require a gain in at least two screening folds versus the submitted configuration.
    eligible = [key for key, auc in scores.items()
                if auc.mean() > scores[reference].mean() and (auc > scores[reference]).sum() >= 2]
    best = max(eligible, key=lambda k: scores[k].mean(), default=reference)
    confirmed = best != reference
    for seed in (73, 101):
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
        splits = [(dev[a], dev[b]) for a, b in cv.split(dev, y[dev])]
        control = evaluate(*reference, seed, splits)
        if best != reference:
            delta = evaluate(*best, seed, splits) - control
            confirmed &= delta.mean() > 0 and (delta > 0).sum() >= 2

    pd.DataFrame(records).to_csv(out / 'folds.csv', index=False)
    decision = dict(candidate=best, confirmed=bool(confirmed))
    if confirmed:
        cfg = replace(base, engineered=best[0], feature_fraction=best[1])
        result = dict(previous, config=asdict(cfg))
        _, decision['submission_sha256'] = final_model(
            train, test, sample, result, out, out / 'c45.pkl')
        decision['config'] = result
    (out / 'decision.json').write_text(json.dumps(decision, indent=2) + '\n')
    return decision


if __name__ == '__main__':
    print(run())
