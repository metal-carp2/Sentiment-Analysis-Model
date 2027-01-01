import unittest
import numpy as np
from research.benchmark import FOLDS
from research.ensemble import grow
from research.phone import phone
from research.speaker import by_speaker, inner
from research.summarize import by_emotion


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

    def test_phone_line_keeps_speech_band_only(self):
        t = np.arange(16000)/16000
        level = lambda hz: np.sqrt(np.mean(phone(np.sin(2*np.pi*hz*t)*.3+np.sin(2*np.pi*1000*t)*.3)[2000:-2000]**2))
        self.assertEqual(len(phone(np.zeros(1001, np.float32)+.1)), 1001)
        self.assertAlmostEqual(level(6000), .3/np.sqrt(2), delta=.02)
        self.assertAlmostEqual(level(60), .3/np.sqrt(2), delta=.02)
        self.assertGreater(level(2000), .28)

    def test_emotion_scores_match_sklearn(self):
        from sklearn.metrics import confusion_matrix, f1_score
        rng = np.random.default_rng(0)
        y, p = rng.integers(0, 4, 200), rng.random((200, 4))
        out = by_emotion(p, y, list('abcd'))
        self.assertAlmostEqual(out['macro_f1'], f1_score(y, p.argmax(1), average='macro'))
        self.assertAlmostEqual(out['weighted_f1'], f1_score(y, p.argmax(1), average='weighted'))
        self.assertEqual(out['confusion'], confusion_matrix(y, p.argmax(1)).tolist())

    def test_ensemble_prefers_the_better_model(self):
        y = np.tile(np.arange(4), 10)
        good, bad = np.eye(4)[y]*.9+.025, np.eye(4)[(y+1) % 4]*.9+.025
        self.assertEqual(set(grow({'good': good, 'bad': bad}, y)), {'good'})


if __name__ == '__main__':
    unittest.main()
