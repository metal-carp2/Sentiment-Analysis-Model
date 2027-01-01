"""Corpus voting: one expert per source corpus votes on each clip from an unseen corpus.

Implements the third method in docs/protocol.md. Writes docs/voting.json.
"""
import argparse
import itertools
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.corpora import SHARED, build
from research.features import extract
from research.metrics import recall
from research.rehearsal import summary
from research.transfer import divide, probe, scale_by, score

SEEN, NEW = ('ravdess', 'crema', 'tess'), ('emodb', 'mess', 'albemo')
CORPORA = SEEN+NEW


def fit(z, y, speaker, corpus, sources, seed):
    """Train one probe on the training speakers of the given corpora and score every clip."""
    torch.set_num_threads(1)
    parts = divide(speaker, corpus, CORPORA, seed)
    use = {k: v[np.isin(corpus[v], sources)] for k, v in parts.items()}
    train, stop = use['train'], use['stop']
    if not len(stop):  # TESS alone has no spare speakers
        mask = np.random.default_rng(seed).random(len(train)) < .1
        train, stop = train[~mask], train[mask]
    return score(probe(z[train], y[train], z[stop], y[stop], seed), z)


def votes(experts, joint, knows):
    """Average probability given to the joint prediction by experts that know that emotion."""
    chosen = joint.argmax(1)
    share = np.stack([p[np.arange(len(joint)), chosen] for p in experts])
    able = np.stack([k[chosen] for k in knows])
    return (share*able).sum(0)/np.maximum(able.sum(0), 1)


def inputs(joint, share):
    top = np.clip(joint.max(1), 1e-6, 1-1e-6)
    return np.column_stack([np.log(top/(1-top)), share, np.full(len(share), share.mean())])


def judge(x, correct, weight):
    mean, spread = np.average(x, axis=0, weights=weight), x.std(0)+1e-6
    model = LogisticRegression(C=1.).fit((x-mean)/spread, correct, sample_weight=weight*len(x)/weight.sum())
    return lambda new: model.predict_proba((new-mean)/spread)[:, 1]


def evaluate(joints, experts, y, speaker, corpus, target, seed):
    sources = [c for c in CORPORA if c != target]
    knows = {c: np.isin(np.arange(len(SHARED)), y[corpus == c]) for c in CORPORA}

    def view(held, rest):
        rows = np.flatnonzero(corpus == held)
        joint = joints[frozenset(rest)][rows]
        return joint, [experts[c][rows] for c in rest], [knows[c] for c in rest], y[rows]

    held = []
    for h in sources:
        joint, panel, able, truth = view(h, [c for c in sources if c != h])
        held.append((inputs(joint, votes(panel, joint, able)), joint.max(1), joint.argmax(1) == truth))
    weight = np.concatenate([np.full(len(c), 1/len(c)) for _, _, c in held])
    correct = np.concatenate([c for _, _, c in held])
    x = np.concatenate([a for a, _, _ in held])
    group = np.concatenate([np.full(len(c), i) for i, (_, _, c) in enumerate(held)])
    fair = np.zeros(len(x))
    for i in range(len(held)):
        out = group == i
        fair[out] = judge(x[~out], correct[~out], weight[~out])(x[out])

    joint, panel, able, truth = view(target, sources)
    share, right = votes(panel, joint, able), joint.argmax(1) == truth
    home = divide(speaker, corpus, CORPORA, seed)['calibration']
    home = home[np.isin(corpus[home], sources)]
    p = joints[frozenset(sources)][home]
    knowing = np.stack(able)
    blend = joint/2+(np.stack(panel)*knowing[:, None]).sum(0)/np.maximum(knowing.sum(0), 1)/2
    return {'target': target, 'seed': seed, 'clips': len(truth), 'accuracy': float(right.mean()),
            'recall': recall(truth, joint.argmax(1), len(SHARED)), 'blend_recall': recall(truth, blend.argmax(1), len(SHARED)),
            'blend_accuracy': float((blend.argmax(1) == truth).mean()), 'vote_share': float(share.mean()),
            'rehearsal_accuracy': {h: float(c.mean()) for h, (_, _, c) in zip(sources, held)},
            'home': summary(joint.max(1), right, (p.max(1), p.argmax(1) == y[home])),
            'crossed': summary(joint.max(1), right, (np.concatenate([c for _, c, _ in held]), correct, weight)),
            'voting': summary(judge(x, correct, weight)(inputs(joint, share)), right, (fair, correct, weight))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=ROOT/'docs/voting.json')
    parser.add_argument('--seeds', type=int, default=5)
    args = parser.parse_args()
    deep, labels, speaker, corpus = [], [], [], []
    for extra in (False, True):
        data = build(args.data, extra)
        keep = np.isin(data['emotion'], SHARED)
        labels += data['emotion'][keep].tolist()
        speaker += data['speaker'][keep].tolist()
        corpus += data['corpus'][keep].tolist()
        features = extract(args.data, extra=extra)
        rows = np.flatnonzero(keep)
        deep.append(np.concatenate([np.asarray(features[r], np.float32)[:, 1:].mean(1) for r in np.array_split(rows, 20)]))
        del data
    y, speaker, corpus = np.array([SHARED.index(e) for e in labels]), np.array(speaker), np.array(corpus)
    z = scale_by(np.concatenate(deep), None, corpus, True)
    del deep
    groups = [(c,) for c in CORPORA]+[tuple(c for c in CORPORA if c not in out) for n in (1, 2) for out in itertools.combinations(CORPORA, n)]
    jobs = [(g, s) for s in range(args.seeds) for g in groups]
    done = dict(zip(jobs, Parallel(n_jobs=max(1, (os.cpu_count() or 2)//2), verbose=2)(
        delayed(fit)(z, y, speaker, corpus, g, s) for g, s in jobs)))
    rows = []
    for s in range(args.seeds):
        joints = {frozenset(g): done[g, s] for g in groups if len(g) > 1}
        experts = {g[0]: done[g, s] for g in groups if len(g) == 1}
        rows += [evaluate(joints, experts, y, speaker, corpus, t, s) for t in CORPORA]
    args.output.write_text(json.dumps(rows, indent=1)+'\n', encoding='utf-8')
    for t in CORPORA:
        here = [r for r in rows if r['target'] == t]
        mean = lambda f: np.mean([f(r) for r in here])
        print(f"{t:<8} n {here[0]['clips']} accuracy {mean(lambda r: r['accuracy']):.3f} recall {mean(lambda r: r['recall']):.3f} "
              f"blend recall {mean(lambda r: r['blend_recall']):.3f} vote share {mean(lambda r: r['vote_share']):.3f}")
        for k in ('home', 'crossed', 'voting'):
            print('   '+k.ljust(9)+'  '.join(f'{m} {mean(lambda r: r[k][m]):.3f}' for m in
                                            ('gap', 'coverage', 'kept_coverage', 'normalized_aurc', 'top_quarter', 'top_half')))


if __name__ == '__main__':
    main()
