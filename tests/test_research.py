import unittest
import numpy as np
from research.metrics import calibration_error, cutoff, keep_promises, normalized_aurc, recall


class MetricTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.confidence = rng.random(20000)
        self.correct = rng.random(20000) < self.confidence

    def test_normalized_aurc_ends(self):
        self.assertAlmostEqual(normalized_aurc(self.correct.astype(float), self.correct), 0)
        noise = np.random.default_rng(1).random(20000)
        self.assertAlmostEqual(normalized_aurc(noise, self.correct), 1, delta=.05)
        self.assertLess(normalized_aurc(self.confidence, self.correct), .6)

    def test_honest_confidence_has_no_calibration_error(self):
        self.assertLess(calibration_error(self.confidence, self.correct), .02)
        self.assertGreater(calibration_error(np.sqrt(self.confidence), self.correct), .1)

    def test_cutoff_reaches_promise_or_refuses(self):
        t = cutoff(self.confidence, self.correct, .8)
        self.assertGreaterEqual(self.correct[self.confidence >= t].mean(), .8)
        self.assertAlmostEqual(t, .6, delta=.03)
        self.assertEqual(cutoff(np.ones(100), np.zeros(100, bool), .6), float('inf'))

    def test_tied_scores_are_accepted_together(self):
        confidence, correct = np.ones(100), np.arange(100) < 50
        self.assertEqual(cutoff(confidence, correct, .6), float('inf'))

    def test_gap_is_zero_at_home_and_grows_when_confidence_lies(self):
        half = slice(0, 10000), slice(10000, None)
        home = keep_promises((self.confidence[half[0]], self.correct[half[0]]), (self.confidence[half[1]], self.correct[half[1]]))
        self.assertLess(home['gap'], .02)
        worse = np.random.default_rng(2).random(10000) < self.confidence[half[1]]*.5
        away = keep_promises((self.confidence[half[0]], self.correct[half[0]]), (self.confidence[half[1]], worse))
        self.assertGreater(away['gap'], .3)

    def test_recall_ignores_absent_classes(self):
        self.assertEqual(recall(np.array([0, 0, 1]), np.array([0, 1, 1]), 3), .75)


if __name__ == '__main__':
    unittest.main()
