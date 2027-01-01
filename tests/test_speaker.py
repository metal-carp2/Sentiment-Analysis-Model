import unittest
import numpy as np
from research.benchmark import FOLDS
from research.ensemble import grow
from research.speaker import by_speaker, inner


class SpeakerTests(unittest.TestCase):
    def test_scaling_uses_each_speaker_alone(self):
        rng = np.random.default_rng(0)
        x, speaker = rng.normal(size=(40, 3)), np.repeat(['a', 'b'], 20)
        out = by_speaker(x, speaker)
        x[speaker == 'b'] = x[speaker == 'b']*9+4
        np.testing.assert_allclose(by_speaker(x, speaker)[:20], out[:20])
        np.testing.assert_allclose(by_speaker(x, speaker), out, atol=1e-3)

    def test_inner_scores_never_touch_test_actors(self):
        speaker = np.repeat([f'ravdess:{a:02d}' for a in range(1, 25)], 16)
        y = np.tile(np.arange(8), 48)
        x = np.eye(8)[y]+np.random.default_rng(0).normal(size=(len(y), 8))*.1
        rows, p = inner(x, y, speaker, 0, 1.)
        test = {f'ravdess:{a:02d}' for a in FOLDS[0]}
        self.assertFalse(test & set(speaker[rows]))
        self.assertEqual(sorted(rows), np.flatnonzero(~np.isin(speaker, sorted(test))).tolist())
        broken = x.copy()
        broken[np.isin(speaker, sorted(test))] = 1e6
        np.testing.assert_allclose(inner(broken, y, speaker, 0, 1.)[1], p)

    def test_ensemble_prefers_the_better_model(self):
        y = np.tile(np.arange(4), 10)
        good, bad = np.eye(4)[y]*.9+.025, np.eye(4)[(y+1) % 4]*.9+.025
        self.assertEqual(set(grow({'good': good, 'bad': bad}, y)), {'good'})


if __name__ == '__main__':
    unittest.main()
