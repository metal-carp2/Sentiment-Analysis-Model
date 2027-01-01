"""Adapt to a speaker while they talk. Writes docs/live.json, or demo/emotions.npz with --demo.

Uses Whisper features alone. Each test actor "calls" with 20 clips in a random order, and clip n is
scored knowing only clips 1 to n. Settings are chosen on the other actors of each fold.
"""
import argparse
import json
import sys
from itertools import product
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from demo.voice import LAYERS, Judge
from research.benchmark import FOLDS
from research.corpora import ALL

LENGTH = 20
QUIET = [ALL.index('neutral'), ALL.index('calm')]
CALLS = ('mixed', 'mostly_calm', 'calm_start')
SETTINGS = list(product((1, 3, 8), (1, 3), (0, 2, 6)))  # prior, rounds, trust
DEMO = ((3, 33), (12, 27), (13, 17), (2, 38), (1, 55), (24, 10))  # actor and clip of demo/agent.py's callers, drawn at random


def regression(x, y):
    spread = x.std(0)+1e-5
    model = LogisticRegression(C=.003, max_iter=300).fit(x/spread, y)
    return (model.coef_/spread).astype(np.float32), model.intercept_.astype(np.float32)


def fit(x, y, speaker):
    """What the demo needs, learned from these speakers only."""
    voices = sorted(set(speaker.tolist()))
    centre = np.mean([x[speaker == s].mean(0) for s in voices], 0)
    typical = np.mean([x[speaker == s].std(0) for s in voices], 0)+1e-5
    u = (x-centre)/typical
    own = u.copy()
    for s in voices:
        own[speaker == s] -= own[speaker == s].mean(0)
    out = {'centre': centre, 'typical': typical, 'emotions': np.stack([own[y == k].mean(0) for k in range(len(ALL))])}
    out['stranger_weight'], out['stranger_bias'] = regression(u, y)
    out['adapted_weight'], out['adapted_bias'] = regression(own, y)
    out['known_weight'], out['known_bias'] = regression(np.concatenate([scaled(x[speaker == s]) for s in voices]), np.concatenate([y[speaker == s] for s in voices]))
    return out


def scaled(x):
    """One speaker's clips, in units of that speaker's own average and spread."""
    return (x-x.mean(0))/(x.std(0)+1e-5)


def sixty(x, y, speaker, fold):
    """Right answers on a fold's actors: each clip alone, and with all 60 of the actor's clips known."""
    test = np.isin(speaker, [f'ravdess:{a:02d}' for a in FOLDS[fold]])
    judge, right = Judge({**fit(x[~test], y[~test], speaker[~test]), 'settings': (1, 1, 0)}), [0, 0]
    for s in sorted(set(speaker[test].tolist())):
        mine, truth = x[speaker == s], y[speaker == s]
        for i, p in enumerate((judge.stranger(mine), judge.known(mine, mine.mean(0), mine.std(0)+1e-5))):
            right[i] += int((p.argmax(1) == truth).sum())
    return right


def calls(y, seed, draws):
    """Orders in which one actor's clips might arrive."""
    quiet, rest = np.flatnonzero(np.isin(y, QUIET)), np.flatnonzero(~np.isin(y, QUIET))
    for draw in range(draws):
        rng = np.random.default_rng([draw, seed])
        yield 'mixed', rng.permutation(len(y))[:LENGTH]
        a, b = list(rng.permutation(quiet)), list(rng.permutation(rest))
        yield 'mostly_calm', np.array([a.pop() if a and rng.random() < .7 else b.pop() for _ in range(LENGTH)])
        yield 'calm_start', np.concatenate([rng.permutation(quiet)[:8], rng.permutation(rest)[:LENGTH-8]])


def simple(judge, x):
    """The usual approach: subtract the average of the clips heard so far."""
    u = judge.units(x)
    return judge.score(u-u.mean(0), 'adapted')


def replay(saved, x, y, speaker, settings, draws, baselines=False):
    """Share right at each position, as {(method, call): actors x positions}."""
    judges = {k: Judge({**saved, 'settings': np.array(k)}) for k in settings}
    any_judge, out = next(iter(judges.values())), {}
    for s in sorted(set(speaker.tolist())):
        mine = np.flatnonzero(speaker == s)
        found = {}
        for kind, order in calls(y[mine], int(s[-2:]), draws):
            heard, truth = x[mine][order], y[mine][order]
            methods = {k: lambda part, j=j: j(part)[-1] for k, j in judges.items()}
            if baselines:
                methods |= {'stranger': lambda part: any_judge.stranger(part[-1:])[0], 'simple': lambda part: simple(any_judge, part)[-1]}
            for name, method in methods.items():
                right = [method(heard[:n+1]).argmax() == truth[n] for n in range(LENGTH)]
                found.setdefault((name, kind), []).append(right)
        for key, rows in found.items():
            out.setdefault(key, []).append(np.mean(rows, 0))
    return out


def choose(x, y, speaker, parts=4):
    """Settings with the best average over the three kinds of call, on speakers held out in turn."""
    voices, total = sorted(set(speaker.tolist())), {k: [] for k in SETTINGS}
    for k in range(parts):
        held = np.isin(speaker, voices[k::parts])
        found = replay(fit(x[~held], y[~held], speaker[~held]), x[held], y[held], speaker[held], SETTINGS, 2)
        for (name, _), rows in found.items():
            total[name].append(np.mean(rows))
    return max(total, key=lambda k: np.mean(total[k]))


def outer(x, y, speaker, fold):
    test = np.isin(speaker, [f'ravdess:{a:02d}' for a in FOLDS[fold]])
    best = choose(x[~test], y[~test], speaker[~test])
    found = replay(fit(x[~test], y[~test], speaker[~test]), x[test], y[test], speaker[test], [best], 10, baselines=True)
    return best, {('adapted' if name == best else name, kind): rows for (name, kind), rows in found.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--demo', action='store_true', help="only fit the demo's classifier, without the demo's six actors")
    parser.add_argument('--jobs', type=int, default=5)
    args = parser.parse_args()
    with np.load(args.data/'ensemble-none.npz') as saved:
        y, speaker = saved['y'], saved['speaker']
    x = np.load(args.data/'frozen-whisper-large-v3.npy', mmap_mode='r')[:, LAYERS[0]:LAYERS[-1]+1].astype(np.float32).mean(1)
    held = np.isin(speaker, [f'ravdess:{a:02d}' for a, _ in DEMO])
    counts = np.sum(Parallel(n_jobs=args.jobs)(delayed(sixty)(x, y, speaker, f) for f in range(5)), 0).tolist()
    totals = {'clips': len(y), 'first_hearing': counts[0], 'knowing_60_clips': counts[1]}
    print(totals)
    if args.demo:
        best = choose(x[~held], y[~held], speaker[~held])
        own = [x[speaker == f'ravdess:{actor:02d}'] for actor, _ in DEMO]
        np.savez_compressed(ROOT/'demo/emotions.npz', settings=np.array(best), sample_features=np.stack([o[clip] for o, (_, clip) in zip(own, DEMO)]),
                            voice_mean=np.stack([o.mean(0) for o in own]), voice_spread=np.stack([o.std(0)+1e-5 for o in own]),
                            **{k: v.astype(np.float32) for k, v in fit(x[~held], y[~held], speaker[~held]).items()})
        file = ROOT/'docs/live.json'
        file.write_text(json.dumps({**json.loads(file.read_text(encoding='utf-8')), 'totals': totals}, indent=1)+'\n', encoding='utf-8')
        return
    folds = Parallel(n_jobs=args.jobs)(delayed(outer)(x, y, speaker, f) for f in range(5))
    result = {'totals': totals, 'settings': [[int(v) for v in best] for best, _ in folds], 'calls': {}}
    pick = np.random.default_rng(0).integers(0, 24, (10000, 24))
    for kind in CALLS:
        rows = {name: np.concatenate([found[name, kind] for _, found in folds]) for name in ('stranger', 'simple', 'adapted')}
        gain = (rows['adapted']-rows['stranger']).mean(1)
        result['calls'][kind] = {**{name: {'by_position': r.mean(0).tolist(), 'first_5': float(r[:, :5].mean()), 'last_10': float(r[:, 10:].mean()),
                                           'all': float(r.mean())} for name, r in rows.items()},
                                 'gain_ci95': np.percentile(gain[pick].mean(1), [2.5, 97.5]).tolist()}
    (ROOT/'docs/live.json').write_text(json.dumps(result, indent=1)+'\n', encoding='utf-8')
    print(result['settings'])
    for kind, r in result['calls'].items():
        print(kind, {n: {k: round(v, 3) for k, v in r[n].items() if k != 'by_position'} for n in ('stranger', 'simple', 'adapted')}, 'gain', np.round(r['gain_ci95'], 3))


if __name__ == '__main__':
    main()
