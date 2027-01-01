import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from project.dependencies.multimodal_sentiment.construct_model import build_model, fit, predict_proba, set_seed
from project.dependencies.multimodal_sentiment.evaluate import rescale, temperature
from project.dependencies.multimodal_sentiment.extract_corpus import locate, speaker_of
from project.dependencies.multimodal_sentiment.train import VOTE_ORDER, load_data, load_text, load_votes
from project.dependencies.multimodal_sentiment.train_corpus import split_speakers
from speech_emotion.network import load_network, save_bundle
from test_audio import ROOT

DATA = ROOT/'project/dependencies/multimodal_sentiment/datasets/v2.1.csv'


class TrainingTests(unittest.TestCase):
    def toy(self):
        rng = np.random.default_rng(0)
        y = np.arange(200) % 2
        x = (rng.normal(size=(200, 4))+y[:, None]*4+100).astype(np.float32)
        return x, y

    def test_learns_separable_data_and_survives_saving(self):
        x, y = self.toy()
        set_seed(0)
        model = build_model(x[:150], 2)
        fit(model, x[:150], y[:150], x[150:], y[150:], 2, epochs=30)
        before = predict_proba(model, x[150:])
        self.assertGreater((before.argmax(1) == y[150:]).mean(), .95)
        with tempfile.TemporaryDirectory() as folder:
            save_bundle(model, Path(folder)/'bundle', {'labels': ['a', 'b']})
            after = predict_proba(load_network(Path(folder)/'bundle'), x[150:])
        np.testing.assert_allclose(before, after)

    def test_normalization_uses_training_rows_only(self):
        x, _ = self.toy()
        model = build_model(x[:150], 2)
        np.testing.assert_allclose(model.mean.numpy(), x[:150].mean(0), rtol=1e-5)
        self.assertNotIn('mean', dict(model.named_parameters()))

    def test_training_is_repeatable(self):
        x, y = self.toy()
        results = []
        for _ in range(2):
            set_seed(3)
            model = build_model(x[:150], 2)
            fit(model, x[:150], y[:150], x[150:], y[150:], 2, epochs=3)
            results.append(predict_proba(model, x))
        np.testing.assert_array_equal(*results)

    def test_temperature_softens_overconfidence_without_changing_labels(self):
        y = np.array([0, 1]*50)
        p = np.tile([.99, .01], (100, 1))
        t = temperature(p, y)
        self.assertGreater(t, 1)
        scaled = rescale(p, t)
        np.testing.assert_allclose(scaled.sum(1), 1)
        np.testing.assert_array_equal(scaled.argmax(1), p.argmax(1))

    def test_text_and_votes_line_up_with_labels(self):
        x, y, _, labels = load_data(DATA)
        votes = load_votes(DATA)
        self.assertEqual(load_text(DATA).shape, (len(x), 384))
        named = np.array([VOTE_ORDER[i] for i in votes.argmax(1)])
        self.assertGreater((named == np.array(labels)[y]).mean(), .9)

    def test_windows_index_paths_resolve_anywhere(self):
        path = locate('C:\\data\\AudioWAV\\1001_DFA_ANG_XX.wav', '/audio')
        self.assertEqual(path, Path('/audio/AudioWAV/1001_DFA_ANG_XX.wav'))
        self.assertEqual(speaker_of(path), ('crema', '1001'))

    def test_speakers_never_cross_splits(self):
        speaker = np.array([f'a:{i % 10}' for i in range(100)]+['b:1', 'b:2'])
        corpus = np.array(['a']*100+['b']*2)
        train, validation, test = split_speakers(corpus, speaker, 0)
        self.assertFalse(train & validation or train & test or validation & test)
        self.assertTrue({'b:1', 'b:2'} <= train)


if __name__ == '__main__':
    unittest.main()
