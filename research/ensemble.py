"""RAVDESS with frozen encoders, per-speaker scaling and a nested ensemble. Writes docs/speaker.json.

For each test fold the mix of models is chosen only on the other 19 actors. Three settings are scored:
  none     no information about the test speaker
  speaker  scaling from all 60 unlabelled clips of each test actor
  few      scaling from k random unlabelled clips of each test actor, using the same models
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.benchmark import FOLDS
from research.corpora import ALL, build
from research.speaker import by_speaker, inner
from research.summarize import by_emotion, describe

ENCODERS = ('whisper-large-v3', 'wavlm-large', 'hubert-large')
STRENGTHS = (.003, .03)
FEW = (3, 5, 10, 20, 40)


def views(root):
    out = {'egemaps': np.load(root/'frozen-egemaps.npy').astype(np.float32)}
    for name in ENCODERS:
        x = np.load(root/f'frozen-{name}.npy').astype(np.float32)
        n = x.shape[1]
        for label, a, b in (('early', n//6, n//3), ('middle', n//3, 2*n//3), ('late', 2*n//3, n)):
            out[f'{name}:{label}'] = x[:, a:b].mean(1)
    return out


def grow(candidates, truth, steps=12):
    """Greedy selection with replacement: keep adding the model that helps the average most."""
    chosen, total = [], 0
    for _ in range(steps):
        scored = {k: ((total+p).argmax(1) == truth).mean()-1e-3*-np.log(np.take_along_axis((total+p)/(len(chosen)+1), truth[:, None], 1)+1e-9).mean()
                  for k, p in candidates.items()}
        best = max(scored, key=scored.get)
        chosen.append(best)
        total = total+candidates[best]
    return chosen


def final(raw, scaled, speaker, y, fold, strength, adapt):
    """Train on all non-test actors, then score test actors under each way of scaling them."""
    test = np.isin(speaker, [f'ravdess:{a:02d}' for a in FOLDS[fold]])
    x = scaled if adapt else raw
    mean, spread = x[~test].mean(0), x[~test].std(0)+1e-5
    model = LogisticRegression(C=strength, max_iter=300).fit((x[~test]-mean)/spread, y[~test])
    out = {'all': model.predict_proba((x[test]-mean)/spread)}
    if adapt:
        for k in FEW:
            for draw in range(5):
                part = np.zeros_like(raw[test])
                for s in sorted(set(speaker[test].tolist())):
                    mine = np.flatnonzero(speaker[test] == s)
                    seen = np.random.default_rng([draw, k, int(s[-2:])]).choice(mine, k, replace=False)
                    clips = raw[test]
                    # Few clips give a poor spread estimate, so borrow the typical spread of training actors.
                    typical = np.mean([raw[speaker == t].std(0) for t in sorted(set(speaker[~test].tolist()))], 0)
                    own = (k*clips[seen].var(0)+10*typical**2)/(k+10)
                    part[mine] = (clips[mine]-clips[seen].mean(0))/(np.sqrt(own)+1e-5)
                out[k, draw] = model.predict_proba((part-mean)/spread)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=12)
    args = parser.parse_args()
    data = build(args.data)
    keep = data['corpus'] == 'ravdess'
    y, speaker = np.array([ALL.index(e) for e in data['emotion'][keep]]), data['speaker'][keep]
    raw = views(args.data)
    scaled = {k: by_speaker(x, speaker) for k, x in raw.items()}
    results = {}
    for adapt in (False, True):
        source = scaled if adapt else raw
        jobs = [(v, c, f) for f in range(5) for v in raw for c in STRENGTHS]
        found = dict(zip(jobs, Parallel(n_jobs=args.jobs)(delayed(inner)(source[v], y, speaker, f, c) for v, c, f in jobs)))
        mixes, inside = [], []
        for f in range(5):
            candidates = {(v, c): found[v, c, f][1] for v in raw for c in STRENGTHS}
            truth = y[found[jobs[0][0], STRENGTHS[0], f][0]]
            mixes.append(grow(candidates, truth))
            inside.append(float((sum(candidates[k] for k in mixes[-1]).argmax(1) == truth).mean()))
        need = sorted({(v, c, f) for f, mix in enumerate(mixes) for v, c in mix})
        scored = dict(zip(need, Parallel(n_jobs=args.jobs)(delayed(final)(raw[v], scaled[v], speaker, y, f, c, adapt) for v, c, f in need)))
        name = 'speaker' if adapt else 'none'

        def combine(key):
            p = np.zeros((len(y), len(ALL)))
            for f, mix in enumerate(mixes):
                test = np.isin(speaker, [f'ravdess:{a:02d}' for a in FOLDS[f]])
                p[test] = np.mean([scored[v, c, f][key] for v, c in mix], 0)
            return p
        p = combine('all')
        np.savez(args.data/f'ensemble-{name}.npz', p=p, y=y, speaker=speaker)
        results[name] = {'inner_accuracy': inside, 'mix': [[f'{v} C={c}' for v, c in m] for m in mixes], **describe(p, y, speaker), **by_emotion(p, y, ALL),
                         'folds': [float((p.argmax(1) == y)[np.isin(speaker, [f'ravdess:{a:02d}' for a in fold])].mean()) for fold in FOLDS]}
        if adapt:
            results['few'] = {k: [float((combine((k, d)).argmax(1) == y).mean()) for d in range(5)] for k in FEW}
    (ROOT/'docs/speaker.json').write_text(json.dumps(results, indent=1)+'\n', encoding='utf-8')
    for name in ('none', 'speaker'):
        r = results[name]
        print(name, 'inner', np.round(r['inner_accuracy'], 3), 'TEST', round(r['accuracy'], 4), 'ci', np.round(r['ci95'], 3), 'recall', round(r['recall'], 4),
              'folds', np.round(r['folds'], 3), 'answered', np.round(r['answered_accuracy'], 3))
        print('  ', r['mix'][0])
    print('few', {k: round(float(np.mean(v)), 4) for k, v in results['few'].items()})


if __name__ == '__main__':
    main()
