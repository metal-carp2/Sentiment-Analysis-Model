"""Adapt to a speaker while they talk. Writes docs/live.json and the demo's demo/emotions.npz.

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
SAMPLES = [0, 12, 28]  # the clips in samples/: neutral, happy, angry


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
    return out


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
    parser.add_argument('--jobs', type=int, default=5)
    args = parser.parse_args()
    with np.load(args.data/'ensemble-none.npz') as saved:
        y, speaker = saved['y'], saved['speaker']
    x = np.load(args.data/'frozen-whisper-large-v3.npy', mmap_mode='r')[:, LAYERS[0]:LAYERS[-1]+1].astype(np.float32).mean(1)
    example = speaker == 'ravdess:01'
    *folds, final = Parallel(n_jobs=args.jobs)([delayed(outer)(x, y, speaker, f) for f in range(5)]+[delayed(choose)(x[~example], y[~example], speaker[~example])])
    result = {'settings': [[int(v) for v in best] for best, _ in folds], 'demo_settings': [int(v) for v in final], 'calls': {}}
    pick = np.random.default_rng(0).integers(0, 24, (10000, 24))
    for kind in CALLS:
        rows = {name: np.concatenate([found[name, kind] for _, found in folds]) for name in ('stranger', 'simple', 'adapted')}
        gain = (rows['adapted']-rows['stranger']).mean(1)
        result['calls'][kind] = {**{name: {'by_position': r.mean(0).tolist(), 'first_5': float(r[:, :5].mean()), 'last_10': float(r[:, 10:].mean()),
                                           'all': float(r.mean())} for name, r in rows.items()},
                                 'gain_ci95': np.percentile(gain[pick].mean(1), [2.5, 97.5]).tolist()}
    (ROOT/'docs/live.json').write_text(json.dumps(result, indent=1)+'\n', encoding='utf-8')
    others = np.setdiff1d(np.arange(60), SAMPLES)
    np.savez_compressed(ROOT/'demo/emotions.npz', settings=np.array(final),
                        **{k: v.astype(np.float32) for k, v in fit(x[~example], y[~example], speaker[~example]).items()},
                        sample_features=x[example][SAMPLES], example_features=x[example][np.random.default_rng(0).permutation(others)[:12]])
    print(result['settings'], result['demo_settings'])
    for kind, r in result['calls'].items():
        print(kind, {n: {k: round(v, 3) for k, v in r[n].items() if k != 'by_position'} for n in ('stranger', 'simple', 'adapted')}, 'gain', np.round(r['gain_ci95'], 3))


if __name__ == '__main__':
    main()
