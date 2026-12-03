import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.dtl.c45 import (
    C45,
    entropy,
    weighted_entropy,
    information_gain,
    split_information,
    gain_ratio,
)


class TestC45(unittest.TestCase):
    def test_phishing_cost_counts_a_missed_url_twice(self):
        from src.dtl.experiment import BAYES_THRESHOLD, THRESHOLDS, classification

        y = np.array([1, 1, 0])
        probabilities = np.array([0.4, 0.1, 0.4])
        default = classification(y, probabilities, 0.5)
        self.assertEqual((default['fn'], default['fp'], default['cost']), (2, 0, 4))
        self.assertAlmostEqual(BAYES_THRESHOLD, 1 / 3)
        self.assertIn(BAYES_THRESHOLD, THRESHOLDS)
        adjusted = classification(y, probabilities, BAYES_THRESHOLD)
        self.assertEqual((adjusted['fn'], adjusted['fp'], adjusted['cost']), (1, 1, 3))

    def test_reuse_completed_study(self):
        import pandas as pd
        from src.dtl import experiment

        train = pd.DataFrame({'id': ['a', 'b'], 'x': [1, 2], 'target': [0, 1]})

        def write_results(frame, directory, primary):
            for name in experiment.STUDY_FILES:
                (directory / name).write_text('{}' if name == 'config.json' else 'value\n1\n')
            return {}

        with tempfile.TemporaryDirectory() as tmp, patch.object(
            experiment, '_fit_study', side_effect=write_results
        ) as fit:
            out = Path(tmp)
            experiment.run_study(train, out, reuse=True)
            experiment.run_study(train.copy(), out, reuse=True)
            self.assertEqual(fit.call_count, 1)

            train.loc[0, 'x'] = 9
            experiment.run_study(train, out, reuse=True)
            self.assertEqual(fit.call_count, 2)
            (out / 'holdout.csv').write_text('value\n0\n')
            experiment.run_study(train, out, reuse=True)
            self.assertEqual(fit.call_count, 3)
            experiment.run_study(train, out, reuse=False)
            self.assertEqual(fit.call_count, 4)

    def test_entropy_gain_and_missing_outcome(self):
        counts = np.array([[3, 1], [0, 2]])
        h = -(0.75 * math.log2(0.75) + 0.25 * math.log2(0.25))
        self.assertAlmostEqual(entropy([3, 1]), h)
        self.assertEqual(entropy([0, 0]), 0)
        self.assertAlmostEqual(weighted_entropy(counts), 4 * h / 6)
        gain = information_gain(counts, 8)
        self.assertAlmostEqual(gain, 0.75 * (1 - 4 * h / 6))
        self.assertEqual(split_information([4, 2], 8), 1.5)
        self.assertAlmostEqual(gain_ratio(gain, 1.5), gain / 1.5)
        self.assertEqual(gain_ratio(1, 0), 0)

    def test_numeric_against_slow_scan(self):
        rng = np.random.default_rng(83)
        model = C45(min_samples_leaf=2, pruning=False)
        model.fit([[0], [1], [2]], [0, 1, 2])
        # Bandingkan pencarian threshold kumulatif dengan perhitungan langsung
        for _ in range(20):
            x = rng.integers(0, 10, 35).astype(float)
            x[rng.choice(len(x), 6, replace=False)] = np.nan
            y = rng.integers(0, 3, len(x))
            w = rng.uniform(0.1, 2, len(x))
            values = np.unique(x[np.isfinite(x)])
            scores = []
            for a, b in zip(values, values[1:]):
                t = (a + b) / 2
                masks = [x <= t, x > t]
                counts = [np.bincount(y[m], w[m], minlength=3) for m in masks]
                if min(c.sum() for c in counts) >= 2:
                    scores.append((information_gain(counts, w.sum()), t))
            gain, _, threshold = model._candidate(x, y, w, 0)
            reference = max(scores, key=lambda pair: pair[0])
            np.testing.assert_allclose([gain, threshold], reference)
            # Cek besarnya penalti MDL
            model.mdl_correction = True
            corrected, _, _ = model._candidate(x, y, w, 0)
            self.assertAlmostEqual(gain - corrected, math.log2(len(values) - 1) / w.sum())
            model.mdl_correction = False

    def test_multiway_missing_and_unseen(self):
        model = C45(min_samples_leaf=1, pruning=False)
        model.fit(
            [['a'], ['a'], ['b'], ['c'], [None]],
            [0, 0, 1, 2, 1],
            ['categorical'],
        )
        node = model.root_
        self.assertEqual(len(node.children), 3)
        np.testing.assert_allclose(node.children[0].counts, [2, 0.5, 0])
        # Total bobot harus tetap sama setelah pembagian data null
        np.testing.assert_allclose(sum(n.counts for n in node.children.values()), node.counts)
        p = model.predict_proba([[None], ['new'], ['a']])
        np.testing.assert_allclose(p[:2], [[0.4, 0.4, 0.2]]*2)
        np.testing.assert_allclose(p.sum(axis=1), 1)
        self.assertEqual(model.predict([['c']])[0], 2)

    def test_stopping(self):
        for x, y in [([1, 2, 3, 4], [1]*4), ([None]*4, [0, 1]*2),
                     ([5]*4, [0, 1]*2), ([0, 0, 1, 1], [0, 1]*2)]:
            model = C45().fit(np.array(x).reshape(-1, 1), y)
            self.assertFalse(model.root_.children)
            np.testing.assert_allclose(model.predict_proba([[None]]).sum(), 1)

    def test_gain_screen(self):
        y = np.array([0]*10 + [1]*10)
        a = [1]*3 + [0]*7 + [1]*7 + [0]*3
        b = [0]*18 + [1]*2
        model = C45(pruning=False).fit(np.column_stack([a, b]), y)
        ga, ra, _ = model._candidate(np.array(a), y, np.ones(20), 0)
        gb, rb, _ = model._candidate(np.array(b), y, np.ones(20), 1)
        self.assertGreater(ga, gb)
        self.assertGreater(rb, ra)
        # Gain ratio tertinggi blm tentu lolos penyaringan gain
        self.assertEqual(model.root_.feature, 0)

    def test_pruning_removes_weak_split(self):
        X = np.repeat([0, 1], 10)[:, None]
        y = [0]*6 + [1]*4 + [0]*5 + [1]*5
        raw = C45(pruning=False).fit(X, y)
        self.assertEqual(raw.tree_size(), (3, 2, 1))
        self.assertEqual(C45().fit(X, y).tree_size(), (1, 1, 0))

    def test_weight_threshold_and_persistence(self):
        model = C45(
            max_depth=0,
            class_weight={1: 2},
            smoothing=1,
            decision_threshold=0.4,
        )
        model.fit([[0], [1], [2]], [0, 0, 1])
        np.testing.assert_allclose(model.predict_proba([[9]]), [[0.5,0.5]])
        self.assertEqual(model.predict([[9]])[0], 1)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'m.pkl'
            model.save(path)
            np.testing.assert_array_equal(C45.load(path).predict_proba([[1]]), [[0.5,0.5]])

    def test_mixed_types_and_numeric_gaps(self):
        model = C45(pruning=False, min_samples_leaf=1)
        X = [[1, 'a'], [3, 'a'], [None, 'b'], [8, 'a'], [9, np.nan]]
        model.fit(X, [0, 0, 0, 1, 1], ['numerical', 'categorical'])
        p = model.predict_proba([[4, 'a'], [None, 'unknown'], [8, np.nan]])
        self.assertTrue(((p >= 0) & (p <= 1)).all())
        np.testing.assert_allclose(p.sum(axis=1), 1)
        np.testing.assert_array_equal(model.predict([[1, 'a'], [9, 'a']]), [0, 1])

    def test_inferred_categories_and_integer_frame(self):
        import pandas as pd
        model = C45(min_samples_leaf=1).fit([['A', 0], ['B', 0]], [1, 0])
        self.assertEqual(model.feature_types_, ['categorical', 'numerical'])
        np.testing.assert_array_equal(model.predict([['A', 5], ['B', 5]]), [1, 0])
        frame = pd.DataFrame({'n': [1, 1, 2, 2]})
        model.fit(frame, [0, 0, 1, 1])
        np.testing.assert_array_equal(model.predict(frame), [0, 0, 1, 1])

    def test_subtree_raising_end_to_end(self):
        rng = np.random.default_rng(17)
        X = rng.integers(0, 4, (48, 4)).astype(float)
        y = rng.integers(0, 2, len(X))
        X[rng.random(X.shape) < 0.06] = np.nan
        plain = C45().fit(X, y)
        raised = C45(subtree_raising=True).fit(X, y)
        self.assertNotEqual(plain.root_.feature, raised.root_.feature)
        self.assertLess(raised.tree_size()[0], plain.tree_size()[0])
        queue = [raised.root_]
        for node in queue:
            if node.children:
                self.assertAlmostEqual(sum(node.priors.values()), 1)
                np.testing.assert_allclose(sum(c.counts for c in node.children.values()), node.counts)
                queue.extend(node.children.values())
        np.testing.assert_allclose(raised.predict_proba(X).sum(axis=1), 1)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'raised.pkl'
            raised.save(path)
            np.testing.assert_array_equal(raised.predict_proba(X), C45.load(path).predict_proba(X))

    def test_top_n_is_a_view(self):
        from matplotlib import pyplot as plt
        m = C45(min_samples_leaf=1).fit([['a'], ['b'], ['c']], [0, 1, 2], ['categorical'])
        before = m.tree_size()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'tree.png'
            fig = m.visualize_tree(['jenis'], top_n=1, path=path)
            self.assertEqual(len(fig.axes[0].lines), 1)
            self.assertTrue(path.read_bytes().startswith(b'\x89PNG'))
            plt.close(fig)
        # Batas tampilan tidak boleh mengubah tree asli
        self.assertEqual(m.tree_size(), before)

    def test_refit_raised_subtree(self):
        X = np.array([[0.], [0.], [1.], [1.], [np.nan], [2.]])
        y = np.array([0, 0, 1, 1, 0, 1])
        model = C45(subtree_raising=True, min_samples_leaf=1).fit(X[:4], y[:4])
        node, _ = model._refit_subtree(model.root_, X, y, np.arange(6), np.ones(6))
        np.testing.assert_allclose(list(node.priors.values()), [0.4,0.6])
        np.testing.assert_allclose(node.children[0].counts, [2.4, 0])
        np.testing.assert_allclose(sum(c.counts for c in node.children.values()), [3, 3])


if __name__ == '__main__':
    unittest.main()
