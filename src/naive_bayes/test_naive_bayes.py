"""
Unit test Naive Bayes from scratch dan utilitas save/load.
Jalankan dari root repository:  python3 -m src.naive_bayes.test_naive_bayes
"""
import os
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.naive_bayes import CategoricalNaiveBayes, GaussianNaiveBayes, NaiveBayes  # noqa: E402
from src.utils.model_io import BaseModel, load_model, save_model  # noqa: E402

PLAY_TENNIS = [
    ("Sunny", "Hot", "High", "Weak", "No"), ("Sunny", "Hot", "High", "Strong", "No"),
    ("Overcast", "Hot", "High", "Weak", "Yes"), ("Rain", "Mild", "High", "Weak", "Yes"),
    ("Rain", "Cool", "Normal", "Weak", "Yes"), ("Rain", "Cool", "Normal", "Strong", "No"),
    ("Overcast", "Cool", "Normal", "Strong", "Yes"), ("Sunny", "Mild", "High", "Weak", "No"),
    ("Sunny", "Cool", "Normal", "Weak", "Yes"), ("Rain", "Mild", "Normal", "Weak", "Yes"),
    ("Sunny", "Mild", "Normal", "Strong", "Yes"), ("Overcast", "Mild", "High", "Strong", "Yes"),
    ("Overcast", "Hot", "Normal", "Weak", "Yes"), ("Rain", "Mild", "High", "Strong", "No"),
]


def _tennis():
    df = pd.DataFrame(PLAY_TENNIS, columns=["Outlook", "Temp", "Humidity", "Wind", "Play"])
    return df.iloc[:, :4], df["Play"]


def test_play_tennis_sesuai_salindia():
    X, y = _tennis()
    m = CategoricalNaiveBayes(alpha=0).fit(X, y)
    q = pd.DataFrame([["Sunny", "Cool", "High", "Strong"]], columns=X.columns)
    p = np.exp(m._joint_log_likelihood(q))[0]
    # salindia: P(no|...) = 0.0206, P(yes|...) = 0.0053
    assert list(m.classes_) == ["No", "Yes"]
    assert abs(p[0] - 0.0206) < 1e-4 and abs(p[1] - 0.0053) < 1e-4
    assert m.predict(q)[0] == "No"


def test_gaussian_sama_dengan_sklearn():
    from sklearn.datasets import load_breast_cancer
    from sklearn.naive_bayes import GaussianNB
    X, y = load_breast_cancer(return_X_y=True)
    a = GaussianNaiveBayes().fit(X, y).predict_proba(X)
    b = GaussianNB().fit(X, y).predict_proba(X)
    assert np.allclose(a, b, atol=1e-8)


def test_categorical_sama_dengan_sklearn():
    from sklearn.naive_bayes import CategoricalNB
    rng = np.random.default_rng(0)
    X = rng.integers(0, 4, (400, 5))
    y = (X[:, 0] + rng.integers(0, 2, 400) > 2).astype(int)
    a = CategoricalNaiveBayes(alpha=1.0).fit(X, y).predict_proba(X)
    b = CategoricalNB(alpha=1.0).fit(X, y).predict_proba(X)
    assert np.allclose(a, b, atol=1e-8)


def test_mixed_nan_dan_unseen():
    rng = np.random.default_rng(1)
    X = np.column_stack([rng.normal(size=200), rng.integers(0, 3, 200)]).astype(float)
    y = (X[:, 0] > 0).astype(int)
    X[::7, 0] = np.nan
    X[::5, 1] = np.nan
    m = NaiveBayes(categorical_features=[1]).fit(X, y)
    assert m.cat_idx_.tolist() == [1] and m.num_idx_.tolist() == [0]
    P = m.predict_proba(np.array([[np.nan, np.nan], [0.5, 99.0]]))  # semua NaN & kategori unseen
    assert np.allclose(P.sum(axis=1), 1.0) and np.all(np.isfinite(P))
    assert np.allclose(P[0], m.class_prior_)  # semua fitur hilang -> posterior = prior


def test_cost_sensitive_setara_threshold():
    from sklearn.datasets import load_breast_cancer
    X, y = load_breast_cancer(return_X_y=True)
    m = GaussianNaiveBayes().fit(X, y)
    phishing_cost = [[0, 1], [2, 0]]
    alerts = m.predict_cost_sensitive(X, phishing_cost)
    assert np.array_equal(alerts, m.predict_with_threshold(X, 1 / 3))
    assert alerts.sum() >= m.predict(X).sum()

    reversed_cost = [[0, 2], [1, 0]]
    fewer_alerts = m.predict_cost_sensitive(X, reversed_cost)
    assert np.array_equal(fewer_alerts, m.predict_with_threshold(X, 2 / 3))
    assert fewer_alerts.sum() <= m.predict(X).sum()


def test_save_load_pickle_dan_json():
    X, y = _tennis()
    m = CategoricalNaiveBayes().fit(X, y)
    with tempfile.TemporaryDirectory() as d:
        for ext in (".pkl", ".json"):
            path = os.path.join(d, "nb" + ext)
            m.save(path)
            m2 = CategoricalNaiveBayes.load(path)
            assert type(m2) is CategoricalNaiveBayes
            assert np.allclose(m.predict_proba(X), m2.predict_proba(X))
    rng = np.random.default_rng(2)
    Xm = rng.normal(size=(100, 3)); Xm[::9, 1] = np.nan
    ym = rng.integers(0, 2, 100)
    mm = NaiveBayes().fit(Xm, ym)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "mixed.json")
        save_model(mm, p)
        assert np.allclose(load_model(p).predict_proba(Xm), mm.predict_proba(Xm))


class _Node:  # struktur bersarang seperti node DTL
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature, self.threshold, self.left, self.right, self.value = feature, threshold, left, right, value


class _DummyTree(BaseModel):
    def __init__(self):
        self.root = _Node(0, 1.5, _Node(value=0), _Node(value=1))
        self.classes_ = np.array([0, 1])
        self.mapping = {0: "legit", 1: "phishing"}  # key non-string


def test_save_load_untuk_class_lain():
    import types
    # daftarkan class dummy seolah-olah berada di package src agar boleh direkonstruksi dari JSON
    mod = types.ModuleType("src._dummy_for_test")
    _Node.__module__ = _DummyTree.__module__ = mod.__name__
    mod._Node, mod._DummyTree = _Node, _DummyTree
    sys.modules[mod.__name__] = mod
    t = _DummyTree()
    with tempfile.TemporaryDirectory() as d:
        for ext in (".pkl", ".json"):
            p = os.path.join(d, "tree" + ext)
            t.save(p)
            t2 = _DummyTree.load(p)
            assert t2.root.left.value == 0 and t2.root.right.value == 1 and t2.root.threshold == 1.5
            assert t2.mapping[1] == "phishing" and np.array_equal(t2.classes_, t.classes_)
    from sklearn.naive_bayes import GaussianNB  # model scikit-learn juga bisa (pickle)
    sk = GaussianNB().fit([[0.0], [1.0]], [0, 1])
    with tempfile.TemporaryDirectory() as d:
        p = save_model(sk, os.path.join(d, "sk.pkl"))
        assert load_model(p, expected_class=GaussianNB).predict([[0.9]])[0] == 1


def test_json_menolak_modul_luar():
    import json
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "evil.json")
        json.dump({"meta": {}, "model": {"__object__": "os.system", "state": {"__dict__": {}}}}, open(p, "w"))
        try:
            load_model(p)
            raise AssertionError("seharusnya ditolak")
        except ValueError:
            pass


def test_roc_auc_sama_dengan_sklearn():
    from sklearn.metrics import roc_auc_score
    from src.naive_bayes.preprocessing import roc_auc
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 500)
    s = np.round(rng.random(500) + 0.3 * y, 1)  # banyak nilai kembar
    assert abs(roc_auc(y, s) - roc_auc_score(y, s)) < 1e-12


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("OK", name)
