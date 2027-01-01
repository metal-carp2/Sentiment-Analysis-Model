"""Score Whisper alone and fit the demo's classifiers. Writes docs/demo.json and demo/emotions.npz.

Actor 01 speaks in the demo's example, so the saved classifiers are trained on the other 23 actors.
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
from demo.voice import LAYERS, Judge, profile
from research.benchmark import FOLDS
from research.corpora import ALL
from research.speaker import by_speaker

SAMPLES = [0, 12, 28]  # the clips in samples/: neutral, happy, angry
FEW = (5, 10, 15, 20, 40)


def fit(x, y, speaker):
    """Everything the demo needs, learned from these speakers only."""
    out = {'typical': np.mean([x[speaker == s].std(0) for s in sorted(set(speaker.tolist()))], 0)}
    for kind, z in (('none', x), ('speaker', by_speaker(x, speaker))):
        mean, spread = z.mean(0), z.std(0)+1e-5
        model = LogisticRegression(C=.003, max_iter=300).fit((z-mean)/spread, y)
        out |= {f'{kind}_mean': mean, f'{kind}_spread': spread, f'{kind}_weight': model.coef_, f'{kind}_bias': model.intercept_}
    return {k: v.astype(np.float32) for k, v in out.items()}


def score(x, y, speaker, fold):
    """Right answers on the fold's actors, using the demo's own code to predict."""
    test = np.isin(speaker, [f'ravdess:{a:02d}' for a in FOLDS[fold]])
    judge = Judge.__new__(Judge)
    judge.saved = fit(x[~test], y[~test], speaker[~test])
    right = {'none': int((judge(x[test]).argmax(1) == y[test]).sum())}
    for k in FEW+(60,):
        right[k] = 0
        for draw in range(5):
            for s in sorted(set(speaker[test].tolist())):
                mine = np.flatnonzero(speaker == s)
                seen = np.random.default_rng([draw, k, int(s[-2:])]).choice(mine, k, replace=False)
                right[k] += (judge(x[seen], profile(x[seen])).argmax(1) == y[seen]).sum()/k*len(mine)/5
    return right


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.data/'ensemble-none.npz') as saved:
        y, speaker = saved['y'], saved['speaker']
    x = np.load(args.data/'frozen-whisper-large-v3.npy', mmap_mode='r')[:, LAYERS[0]:LAYERS[-1]+1].astype(np.float32).mean(1)
    folds = Parallel(n_jobs=5)(delayed(score)(x, y, speaker, f) for f in range(5))
    result = {str(k): float(sum(f[k] for f in folds)/len(y)) for k in folds[0]}
    (ROOT/'docs/demo.json').write_text(json.dumps(result, indent=1)+'\n', encoding='utf-8')
    example = speaker == 'ravdess:01'
    count, mean, variance = profile(x[example])
    np.savez_compressed(ROOT/'demo/emotions.npz', **fit(x[~example], y[~example], speaker[~example]),
                        example_count=count, example_mean=mean, example_variance=variance,
                        sample_features=x[example][SAMPLES])
    print({k: round(v, 4) for k, v in result.items()})


if __name__ == '__main__':
    main()
