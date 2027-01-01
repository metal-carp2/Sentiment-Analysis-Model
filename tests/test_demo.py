import unittest
import numpy as np
from demo.agent import TONE, finish
from demo.voice import ALL, LAYERS, RATE, Judge, phrases, profile, wanted


class DemoTests(unittest.TestCase):
    def test_recording_is_cut_at_pauses(self):
        t = np.arange(RATE)/RATE
        voice, quiet = np.sin(2*np.pi*220*t).astype(np.float32)*.3, np.zeros(RATE, np.float32)
        times, clips = phrases(np.concatenate([quiet, voice, quiet, voice, quiet]))
        self.assertEqual(len(clips), 2)
        self.assertAlmostEqual(times[0][0], 1, delta=.1)
        self.assertEqual(phrases(np.zeros(5*RATE, np.float32)), ([], []))

    def test_quiet_lines_survive_a_loud_one(self):
        t = np.arange(RATE)/RATE
        voice, rng = np.sin(2*np.pi*220*t), np.random.default_rng(0)
        parts = [np.concatenate([level*voice, np.zeros(RATE)]) for level in (.9, .01, .2)]
        audio = np.concatenate(parts)+rng.normal(size=6*RATE)*3e-4
        self.assertEqual(len(phrases(audio.astype(np.float32))[1]), 3)

    def test_long_speech_is_split_to_six_seconds(self):
        t = np.arange(14*RATE)/RATE
        clips = phrases(np.sin(2*np.pi*220*t).astype(np.float32)*.3)[1]
        self.assertEqual(len(clips), 3)
        self.assertLessEqual(max(map(len, clips)), 6*RATE)

    def test_example_speaker_is_read_correctly(self):
        judge = Judge()
        x = judge.saved['sample_features']
        known = [judge.saved[f'example_{k}'] for k in ('count', 'mean', 'variance')]
        for who in (None, known):
            p = judge(x, who)
            np.testing.assert_allclose(p.sum(1), 1, rtol=1e-5)
            self.assertEqual([ALL[i] for i in p.argmax(1)], ['neutral', 'happy', 'angry'])

    def test_profile_removes_a_constant_shift_in_the_voice(self):
        judge, rng = Judge(), np.random.default_rng(0)
        x = judge.saved['example_mean']+rng.normal(size=(12, 2560))*judge.saved['typical']
        shifted = x+rng.normal(size=2560)
        np.testing.assert_allclose(judge(x, profile(x)), judge(shifted, profile(shifted)), atol=1e-4)

    def test_only_needed_whisper_layers_are_downloaded(self):
        self.assertTrue(wanted('model.encoder.conv1.weight'))
        self.assertTrue(wanted(f'model.encoder.layers.{LAYERS[-1]-1}.fc1.weight'))
        self.assertFalse(wanted(f'model.encoder.layers.{LAYERS[-1]}.fc1.weight'))
        self.assertFalse(wanted('model.decoder.layers.0.fc1.weight'))

    def test_replies_are_cleaned_for_speech(self):
        self.assertEqual(finish('I am **sorry**.\nWhat is the order number? Also, where'), 'I am sorry. What is the order number?')
        self.assertEqual(finish('Thanks. I will loo'), 'Thanks.')
        self.assertEqual(set(TONE), set(ALL))


if __name__ == '__main__':
    unittest.main()
