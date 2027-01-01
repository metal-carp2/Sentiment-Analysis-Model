"""Rehearse deployment on the source corpora, then repeat it on the unseen one.

Implements the second method in docs/protocol.md. Writes docs/rehearsal.json.
"""
import argparse
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.corpora import SHARED, build
from research.features import extract
from research.metrics import keep_promises, normalized_aurc, recall
from research.transfer import CORPORA, divide, probe, scale_by, score

BANDS = ((1, 5), (5, 9), (9, 13))
ROUNDS = 2


def kept_coverage(result, slack=.02):
    """Share of clips answered, counting only promises that were kept."""
    return float(np.mean([r['coverage'] if r['delivered'] is not None and r['delivered'] >= r['promise']-slack else 0.
                          for r in result['rows']]))


def agreed(views):
    """Clips where every probe agrees, keeping the more confident half of each predicted class."""
    mean = views.mean(0)
    label, confidence = mean.argmax(1), mean.max(1)
    same = (views.argmax(2) == label).all(0)
    chosen = []
    for c in range(mean.shape[1]):
        rows = np.flatnonzero(same & (label == c))
        chosen.append(rows[np.argsort(-confidence[rows])][:(len(rows)+1)//2])
    chosen = np.concatenate(chosen)
    return chosen, label[chosen]


def procedure(bands, y, train, stop, unseen, others, seed):
    """Train the probes and adapt them to the unseen clips. Their labels are not read.

    Returns probe outputs before and after adaptation, for the unseen clips and for `others`.
    """
    extra, pseudo, stages = np.array([], int), np.array([], int), []
    for step in range(ROUNDS+1):
        rows = np.concatenate([train, unseen[extra]])
        labels = np.concatenate([y[train], pseudo])
        models = [probe(z[rows], labels, z[stop], y[stop], seed*100+10*step+i) for i, z in enumerate(bands)]
        stages.append([np.stack([score(m, z[part]) for m, z in zip(models, bands)]) for part in (unseen, others)])
        extra, pseudo = agreed(stages[-1][0])
    return stages[0], stages[-1]


def signals(views):
    mean = views.mean(0)
    top = np.sort(mean, 1)
    spread = -(mean*np.log(mean+1e-9)).sum(1)+(views*np.log(views+1e-9)).sum(2).mean(0)
    return np.column_stack([np.log(top[:, -1]/(1-top[:, -1]+1e-6)), top[:, -1]-top[:, -2],
                            (views.argmax(2) == mean.argmax(1)).mean(0), spread])


def confidence(views, y):
    p = views.mean(0)
    return p.max(1), p.argmax(1) == y


def summary(conf, correct, calibration):
    kept = keep_promises(calibration, (conf, correct))
    order = np.argsort(-conf, kind='stable')
    return {'gap': kept['gap'], 'coverage': kept['coverage'], 'kept_coverage': kept_coverage(kept), 'rows': kept['rows'],
            'normalized_aurc': normalized_aurc(conf, correct),
            'top_quarter': float(correct[order[:len(order)//4]].mean()), 'top_half': float(correct[order[:len(order)//2]].mean())}


def run(bands, y, speaker, corpus, target, seed):
    torch.set_num_threads(1)
    sources = [c for c in CORPORA if c != target]
    parts = divide(speaker, corpus, sources, seed)
    known = np.concatenate([parts['train'], parts['stop'], parts['calibration']])
    rehearsed = []
    for held in sources:
        rest = known[corpus[known] != held]
        voices = sorted(set(speaker[rest].tolist()))
        rng = np.random.default_rng(seed)
        mask = (np.isin(speaker[rest], list(rng.choice(voices, max(1, round(.1*len(voices))), replace=False))) if len(voices) >= 4
                else rng.random(len(rest)) < .1)
        unseen = known[corpus[known] == held]
        before, after = procedure(bands, y, rest[~mask], rest[mask], unseen, unseen[:1], seed)
        rehearsed.append((before[0], after[0], y[unseen]))
    away = np.flatnonzero(corpus == target)
    final = procedure(bands, y, parts['train'], parts['stop'], away, parts['calibration'], seed)
    out = {'target': target, 'seed': seed}
    for stage, name in enumerate(('probes', 'adapted')):
        views, home = final[stage]
        conf, correct = confidence(views, y[away])
        pooled = [confidence(r[stage], r[2]) for r in rehearsed]
        crossed = tuple(np.concatenate(v) for v in zip(*pooled))
        x = np.concatenate([signals(r[stage]) for r in rehearsed])
        weight = np.concatenate([np.full(len(r[2]), 1/len(r[2])) for r in rehearsed])
        judge = make_pipeline(StandardScaler(), LogisticRegression(C=1.))
        judge.fit(x, crossed[1], logisticregression__sample_weight=weight*len(x)/weight.sum())
        out[name] = {'accuracy': float(correct.mean()), 'recall': recall(y[away], views.mean(0).argmax(1), len(SHARED)),
                     'home': summary(conf, correct, confidence(home, y[parts['calibration']])),
                     'crossed': summary(conf, correct, crossed),
                     'judge': summary(judge.predict_proba(signals(views))[:, 1], correct, (judge.predict_proba(x)[:, 1], crossed[1]))}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=ROOT/'docs/rehearsal.json')
    parser.add_argument('--seeds', type=int, default=5)
    args = parser.parse_args()
    data = build(args.data)
    keep = np.isin(data['emotion'], SHARED)
    y = np.array([SHARED.index(e) for e in data['emotion'][keep]])
    speaker, corpus = data['speaker'][keep], data['corpus'][keep]
    deep = np.asarray(extract(args.data)[keep], dtype=np.float32)
    bands = [scale_by(deep[:, a:b].mean(1), None, corpus, True) for a, b in BANDS]
    del data, deep
    rows = Parallel(n_jobs=max(1, (os.cpu_count() or 2)//2))(
        delayed(run)(bands, y, speaker, corpus, t, s) for s in range(args.seeds) for t in CORPORA)
    args.output.write_text(json.dumps(rows, indent=1)+'\n', encoding='utf-8')
    for t in CORPORA:
        here = [r for r in rows if r['target'] == t]
        for name in ('probes', 'adapted'):
            mean = lambda f: np.mean([f(r[name]) for r in here])
            print(f"{t:<8}{name:<8} acc {mean(lambda r: r['accuracy']):.3f} recall {mean(lambda r: r['recall']):.3f}")
            for k in ('home', 'crossed', 'judge'):
                print('   '+k.ljust(9)+'  '.join(f'{m} {mean(lambda r: r[k][m]):.3f}' for m in
                                                ('gap', 'coverage', 'kept_coverage', 'normalized_aurc', 'top_quarter', 'top_half')))


if __name__ == '__main__':
    main()
