import unittest
import numpy as np
from research.metrics import cutoff, kept_coverage
from research.rehearsal import agreed
from research.transfer import divide, scale_by
from research.voting import CORPORA, evaluate, votes


class VotingTests(unittest.TestCase):
    def test_experts_only_vote_on_emotions_they_know(self):
        joint = np.array([[.9, .1], [.2, .8]])
        sure, never = np.array([[1., 0.], [0., 1.]]), np.array([[0., 1.], [1., 0.]])
        share = votes([sure, never], joint, [np.array([True, True]), np.array([False, True])])
        np.testing.assert_allclose(share, [1., .5])

    def test_weights_let_small_corpora_count(self):
        confidence = np.concatenate([np.linspace(.5, 1, 1000), np.linspace(.5, 1, 100)])
        correct = np.concatenate([np.ones(1000, bool), np.zeros(100, bool)])
        self.assertLess(cutoff(confidence, correct, .8), .6)
        weight = np.concatenate([np.full(1000, 1/1000), np.full(100, 1/100)])
        self.assertEqual(cutoff(confidence, correct, .8, weight=weight), float('inf'))

    def test_kept_coverage_punishes_broken_promises_and_silence(self):
        row = lambda d, c: {'promise': .8, 'delivered': d, 'coverage': c}
        self.assertEqual(kept_coverage({'rows': [row(.85, .6), row(.7, 1.), row(None, 0.), row(.79, .4)]}), .25)

    def test_speaker_parts_do_not_overlap(self):
        corpus = np.repeat(['a', 'b'], [40, 4])
        speaker = np.array([f'a{i//2}' for i in range(40)]+['b0', 'b0', 'b1', 'b1'])
        parts = [set(speaker[v]) for v in divide(speaker, corpus, ['a', 'b'], 0).values()]
        self.assertEqual(sum(map(len, parts)), len(set().union(*parts)))
        self.assertTrue({'b0', 'b1'} <= parts[0])

    def test_scaling_is_per_corpus(self):
        x = np.concatenate([np.random.default_rng(0).normal(5, 2, (50, 3)), np.random.default_rng(1).normal(-9, 1, (50, 3))])
        z = scale_by(x, None, np.repeat(['a', 'b'], 50), True)
        for half in (z[:50], z[50:]):
            np.testing.assert_allclose(half.mean(0), 0, atol=1e-5)
            np.testing.assert_allclose(half.std(0), 1, atol=1e-4)

    def test_adaptation_needs_every_probe_to_agree(self):
        views = np.array([[[.9, .1], [.6, .4]], [[.8, .2], [.3, .7]]])
        rows, labels = agreed(views)
        self.assertEqual((rows.tolist(), labels.tolist()), ([0], [0]))

    def test_target_labels_do_not_reach_predictions_or_cutoffs(self):
        rng = np.random.default_rng(0)
        corpus = np.repeat(CORPORA, 60)
        speaker = np.array([f'{c}{i//6}' for c in CORPORA for i in range(60)])
        y = np.tile(np.arange(6), 60)
        p = lambda: rng.dirichlet(np.ones(6), 360)*.5+np.eye(6)[y]*.5*rng.random((360, 1))
        target = 'mess'
        sources = [c for c in CORPORA if c != target]
        joints = {frozenset(sources): p(), **{frozenset(c for c in sources if c != h): p() for h in sources}}
        experts = {c: p() for c in CORPORA}
        first = evaluate(joints, experts, y, speaker, corpus, target, 0)
        changed = y.copy()
        changed[corpus == target] = (y[corpus == target]+1) % 6
        second = evaluate(joints, experts, changed, speaker, corpus, target, 0)
        for method in ('home', 'crossed', 'voting'):
            self.assertEqual([r['coverage'] for r in first[method]['rows']], [r['coverage'] for r in second[method]['rows']])
        self.assertNotEqual(first['accuracy'], second['accuracy'])


if __name__ == '__main__':
    unittest.main()
