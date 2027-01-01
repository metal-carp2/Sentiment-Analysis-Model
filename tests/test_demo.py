import unittest
import numpy as np
from demo.agent import CALLERS, OPENERS, TONE, finish, greet
from demo.voice import ALL, LAYERS, RATE, Judge, phrases, wanted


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

    def test_callers_get_the_expected_emotions(self):
        judge = Judge()
        x, acted = judge.saved['sample_features'], [caller[1] for caller in CALLERS]
        first, known = judge.stranger(x), judge.known(x, judge.saved['voice_mean'], judge.saved['voice_spread'])
        np.testing.assert_allclose(known.sum(1), 1, rtol=1e-5)
        self.assertEqual([ALL[i] for i in known.argmax(1)], acted)
        self.assertEqual([ALL[i] == mood for i, mood in zip(first.argmax(1), acted)], [True, False, True, True, True, True])

    def test_adapting_finds_the_voice_under_a_one_sided_mood(self):
        """Six calm phrases from a shifted voice: plain averaging would erase the calm, this should not."""
        size, kinds, rng = 400, len(ALL), np.random.default_rng(0)
        emotions = rng.normal(size=(kinds, size))
        weight = emotions/size*4
        bias = -(emotions**2).sum(1)/size*2
        saved = {'centre': np.zeros(size), 'typical': np.ones(size), 'emotions': emotions, 'settings': np.array([1, 3, 0]),
                 'stranger_weight': weight, 'stranger_bias': bias, 'adapted_weight': weight*3, 'adapted_bias': bias*3}
        voice = rng.normal(size=size)*.7
        calm = emotions[ALL.index('calm')]+voice+rng.normal(size=(6, size))*.3
        judge = Judge(saved)
        adapted = judge(calm)[:, ALL.index('calm')].mean()
        averaged = judge.score(calm-calm.mean(0), 'adapted')[:, ALL.index('calm')].mean()
        self.assertGreater(adapted, .9)
        self.assertLess(averaged, .5)

    def test_mood_changes_get_an_opening_line(self):
        self.assertEqual(greet("I'm sorry to hear that. What is the order number?", 'angry'), OPENERS['angry']+' What is the order number?')
        self.assertEqual(greet('What is the order number?', 'neutral'), 'What is the order number?')
        self.assertEqual(greet('I understand.', 'sad'), OPENERS['sad']+' I understand.')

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
