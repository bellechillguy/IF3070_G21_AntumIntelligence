import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.linear_model import Lasso, LinearRegression, Ridge

from src.linear_regression.linear_regression import linreg_fit, linreg_predict
from src.utils.model_io import load_model, save_model


class LinearRegressionTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        X = rng.normal(loc=3, size=(200, 4))
        self.X = np.column_stack([X, X[:, 0]])  # kolom kolinear
        self.y = self.X @ [4, -2, 0.5, 0, 3] + 7 + rng.normal(size=200)

    def assert_matches(self, reference, **params):
        expected = reference.fit(self.X, self.y).predict(self.X)
        model = linreg_fit(self.X, self.y, tol=1e-10, **params)
        np.testing.assert_allclose(linreg_predict(self.X, *model), expected, atol=1e-6)

    def test_without_regularization(self):
        for solver in ('gd', 'normal'):
            with self.subTest(solver=solver):
                self.assert_matches(LinearRegression(), solver=solver)

    def test_l2_matches_ridge(self):
        for solver in ('gd', 'normal'):
            with self.subTest(solver=solver):
                self.assert_matches(Ridge(alpha=0.1 * len(self.y)),
                                    solver=solver, penalty='l2', alpha=0.1)

    def test_l1_matches_lasso(self):
        self.assert_matches(Lasso(alpha=0.1, tol=1e-12, max_iter=100000),
                            penalty='l1', alpha=0.1)

    def test_intercept_is_not_regularized(self):
        for penalty in ('l1', 'l2'):
            with self.subTest(penalty=penalty):
                coef, intercept = linreg_fit(self.X, self.y, penalty=penalty, alpha=1e6)
                np.testing.assert_allclose(coef, 0, atol=1e-4)
                self.assertAlmostEqual(intercept, self.y.mean(), places=2)

    def test_save_and_load(self):
        model = linreg_fit(self.X, self.y)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'models' / 'linreg.pkl'
            save_model(model, path)
            restored = load_model(path)
        np.testing.assert_array_equal(linreg_predict(self.X, *restored),
                                      linreg_predict(self.X, *model))

    def test_rejects_invalid_input(self):
        with self.assertRaises(ValueError):
            linreg_fit([[1.0], [np.nan]], [1, 2])
        with self.assertRaises(ValueError):
            linreg_fit(self.X, self.y, solver='sgd')
        with self.assertRaises(ValueError):
            linreg_fit(self.X, self.y, solver='normal', penalty='l1')
        with self.assertRaises(ValueError), np.errstate(all='ignore'):
            linreg_fit(self.X, self.y, learning_rate=10, max_iter=1000)


if __name__ == '__main__':
    unittest.main()
