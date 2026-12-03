"""
Unit test save/load model (pickle dan JSON).
Jalankan dari root repository:  python -m unittest src.utils.test_model_io
"""
import json
import os
import sys
import tempfile
import types
import unittest

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.utils.model_io import BaseModel, load_model, save_model


class _Node:  # struktur bersarang seperti node DTL
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature, self.threshold, self.left, self.right, self.value = feature, threshold, left, right, value


class _DummyTree(BaseModel):
    def __init__(self):
        self.root = _Node(0, 1.5, _Node(value=0), _Node(value=1))
        self.classes_ = np.array([0, 1])
        self.mapping = {0: "legit", 1: "phishing"}  # key non-string


class TestModelIO(unittest.TestCase):
    def test_save_load_class_src(self):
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

    def test_sklearn_pickle_dan_json(self):
        X = pd.DataFrame({"a": [1.0, np.nan, 3.0, 4.0], "b": [10.0, 20.0, np.nan, 40.0],
                          "c": ["x", "y", None, "x"]})
        prep = ColumnTransformer([
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), ["a", "b"]),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                              ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), ["c"]),
        ]).fit(X)
        sk = GaussianNB().fit([[0.0], [1.0]], [0, 1])
        with tempfile.TemporaryDirectory() as d:
            for ext in (".pkl", ".json"):
                p = save_model({"prep": prep, "nb": sk}, os.path.join(d, "bundle" + ext))
                loaded = load_model(p)
                np.testing.assert_array_equal(loaded["prep"].transform(X), prep.transform(X))
                assert loaded["nb"].predict([[0.9]])[0] == 1

    def test_json_menolak_modul_luar(self):
        payloads = [{"__object__": "os.system", "state": {"__dict__": {}}},
                    {"__type__": "builtins.eval"},
                    {"__object__": "numpyx.Evil", "state": {"__dict__": {}}}]
        with tempfile.TemporaryDirectory() as d:
            for payload in payloads:
                p = os.path.join(d, "evil.json")
                with open(p, "w") as f:
                    json.dump({"meta": {}, "model": payload}, f)
                with self.assertRaises(ValueError):
                    load_model(p)


if __name__ == "__main__":
    unittest.main()
