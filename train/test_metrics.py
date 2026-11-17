"""Tests for metrics.py (numpy only; no PyTorch needed)."""
import json
import math
import os
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import metrics
from eyedata import Sample


def S(label, ear=0.3, person="p", condition="normal", path="x.png"):
    return Sample(path, "rel", label, person, "s", condition, "right", ear)


class TestAUC(unittest.TestCase):
    def test_known_values(self):
        self.assertAlmostEqual(metrics.auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]), 0.75)
        self.assertEqual(metrics.auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertEqual(metrics.auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]), 0.0)

    def test_ties_count_half(self):
        self.assertEqual(metrics.auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]), 0.5)

    def test_single_class_is_nan(self):
        self.assertTrue(math.isnan(metrics.auc([1, 1, 1], [0.1, 0.2, 0.3])))


class TestSummarize(unittest.TestCase):
    def test_counts_and_rates(self):
        y = [1, 1, 1, 1, 0, 0, 0, 0]
        p = [0.9, 0.8, 0.7, 0.2, 0.6, 0.1, 0.1, 0.1]
        m = metrics.summarize(y, p, 0.5)
        self.assertEqual((m["tp"], m["fp"], m["tn"], m["fn"]), (3, 1, 3, 1))
        self.assertAlmostEqual(m["accuracy"], 6 / 8)
        self.assertAlmostEqual(m["recall"], 3 / 4)
        self.assertAlmostEqual(m["precision"], 3 / 4)
        self.assertAlmostEqual(m["specificity"], 3 / 4)
        self.assertAlmostEqual(m["f1"], 0.75)

    def test_f2_weights_recall_more_than_precision(self):
        # same F1-style balance but recall-heavy vs precision-heavy
        recall_heavy = metrics.summarize([1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 0, 0], 0.5)
        precise = metrics.summarize([1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0, 0, 0], 0.5)
        self.assertGreater(recall_heavy["f2"], precise["f2"])

    def test_undefined_rates_are_nan_not_errors(self):
        m = metrics.summarize([0, 0, 0], [0.1, 0.2, 0.3], 0.5)    # no closed eyes at all
        self.assertTrue(math.isnan(m["recall"]))
        self.assertTrue(math.isnan(m["precision"]))
        self.assertEqual(m["accuracy"], 1.0)


class TestBestThreshold(unittest.TestCase):
    def test_separable_data_is_split_perfectly(self):
        y = [0] * 50 + [1] * 50
        s = list(np.linspace(0.0, 0.4, 50)) + list(np.linspace(0.6, 1.0, 50))
        thr = metrics.best_threshold(y, s)
        self.assertEqual(metrics.summarize(y, s, thr)["accuracy"], 1.0)
        self.assertTrue(0.4 < thr <= 0.6)

    def test_prefers_recall_over_false_alarms_with_beta_2(self):
        # overlapping scores: the F2-optimal threshold must catch (nearly) all closed eyes
        rng = np.random.default_rng(0)
        y = np.array([0] * 200 + [1] * 200)
        s = np.concatenate([rng.normal(0.35, 0.15, 200), rng.normal(0.65, 0.15, 200)])
        t2 = metrics.best_threshold(y, s, beta=2.0)
        t1 = metrics.best_threshold(y, s, beta=1.0)
        self.assertLessEqual(t2, t1)
        self.assertGreaterEqual(metrics.summarize(y, s, t2)["recall"],
                                metrics.summarize(y, s, t1)["recall"])

    def test_needs_both_classes(self):
        with self.assertRaises(ValueError):
            metrics.best_threshold([1, 1, 1], [0.1, 0.5, 0.9])

    def test_ear_baseline_threshold_via_negative_scores(self):
        samples = [S(0, ear=e) for e in (0.28, 0.30, 0.32, 0.29)] + \
                  [S(1, ear=e) for e in (0.08, 0.10, 0.12, 0.09)]
        scores = metrics.ear_scores(samples)
        thr = metrics.best_threshold([s.label for s in samples], scores)
        self.assertEqual(metrics.summarize([s.label for s in samples], scores, thr)["accuracy"], 1.0)
        # a new person's closed eye (EAR 0.11) is caught, an open eye (0.31) is not
        self.assertTrue(-0.11 >= thr)
        self.assertFalse(-0.31 >= thr)

    def test_missing_ear_counts_as_open(self):
        scores = metrics.ear_scores([S(1, ear=float("nan")), S(1, ear=0.1)])
        self.assertLess(scores[0], scores[1])


class TestBreakdown(unittest.TestCase):
    def test_per_condition_rows(self):
        samples = ([S(0, 0.30, condition="normal")] * 3 + [S(1, 0.10, condition="normal")] * 3 +
                   [S(0, 0.09, condition="lookdown")] * 3 + [S(1, 0.08, condition="lookdown")] * 3)
        y = [s.label for s in samples]
        # a CNN that is right everywhere; EAR (threshold 0.2) fails on lookdown-open frames
        cnn = [float(v) for v in y]
        ear = metrics.ear_scores(samples)
        rows = metrics.breakdown(samples, y, cnn, 0.5, ear, -0.20)
        by = {r["group"]: r for r in rows}
        self.assertEqual(set(by), {"normal", "lookdown", "ALL"})
        self.assertEqual(by["normal"]["cnn_acc"], 1.0)
        self.assertEqual(by["normal"]["ear_acc"], 1.0)
        self.assertEqual(by["lookdown"]["cnn_acc"], 1.0)
        self.assertEqual(by["lookdown"]["ear_acc"], 0.5)      # all lookdown frames look 'closed' to EAR
        self.assertEqual(by["ALL"]["n"], 12)
        table = metrics.format_table(rows)
        self.assertIn("lookdown", table)
        self.assertIn("100.0%", table)
        self.assertIn("50.0%", table)

    def test_group_with_one_class_shows_dash_not_crash(self):
        samples = [S(0, condition="a"), S(0, condition="a"), S(1, 0.1, condition="b"), S(0, condition="b")]
        y = [s.label for s in samples]
        rows = metrics.breakdown(samples, y, [0.1, 0.2, 0.9, 0.1], 0.5, metrics.ear_scores(samples), -0.2)
        self.assertIn("-", metrics.format_table(rows))


class TestSaveErrorsAndJson(unittest.TestCase):
    def test_save_errors_orders_by_confidence_and_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            samples = []
            for i in range(5):
                path = os.path.join(tmp, f"{i}.png")
                cv2.imwrite(path, np.full((96, 96), 100 + i, np.uint8))
                samples.append(S(i % 2, path=path))
            probs = [0.95, 0.05, 0.3, 0.7, 0.2]      # idx 0 correct? labels 0,1,0,1,0
            # labels: 0,1,0,1,0 -> predictions at 0.5: 1,0,0,1,0 -> wrong: idx 0 (p .95), idx 1 (p .05)
            out = os.path.join(tmp, "errors")
            n = metrics.save_errors(samples, probs, 0.5, out, limit=1)
            self.assertEqual(n, 2)
            files = sorted(os.listdir(out))
            self.assertEqual(len(files), 1)                    # limited to the single worst
            self.assertTrue(files[0].startswith("00_"))
            self.assertEqual(metrics.save_errors(samples[:1] * 0, [], 0.5, out), 0)

    def test_to_jsonable_handles_numpy_and_nan(self):
        obj = {"a": np.float32(0.5), "b": float("nan"), "c": [np.int64(3)], "d": {"e": None}}
        text = json.dumps(metrics.to_jsonable(obj))
        self.assertEqual(json.loads(text), {"a": 0.5, "b": None, "c": [3], "d": {"e": None}})


if __name__ == "__main__":
    unittest.main()