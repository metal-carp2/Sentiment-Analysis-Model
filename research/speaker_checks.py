"""Stress tests for per-speaker scaling on RAVDESS. Writes docs/speaker_checks.json.

These run after the main result and choose nothing. They ask whether the gain survives shuffled
labels, and what happens when a new speaker's sample clips do not cover a mix of emotions.
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.benchmark import FOLDS
from research.corpora import ALL, build
from research.ensemble import ENCODERS, views
from research.speaker import by_speaker, predict


def score(features, train_y, y, speaker, sample=None):
    """Average the encoders' probabilities. `sample` marks the clips that test speakers are scaled from."""
    p = np.zeros((len(y), len(ALL)))
    for fold in FOLDS:
        test = np.isin(speaker, [f'ravdess:{a:02d}' for a in fold])
        for raw, scaled in features:
            x = scaled.copy()
            if sample is not None:
                for s in set(speaker[test].tolist()):
                    mine = speaker == s
                    seen = raw[mine & sample]
                    x[mine] = (raw[mine]-seen.mean(0))/(seen.std(0)+1e-5)
            p[test] += predict(x, train_y, np.flatnonzero(~test), np.flatnonzero(test), .003)
    return float((p.argmax(1) == y).mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=7)
    args = parser.parse_args()
    data = build(args.data)
    keep = data['corpus'] == 'ravdess'
    emotion, speaker = data['emotion'][keep], data['speaker'][keep]
    y = np.array([ALL.index(e) for e in emotion])
    raw = views(args.data)
    base = [(raw[f'{n}:middle'], by_speaker(raw[f'{n}:middle'], speaker)) for n in ENCODERS]
    sound = [(raw['egemaps'], by_speaker(raw['egemaps'], speaker))]
    mixed, rng = y.copy(), np.random.default_rng(0)
    for s in sorted(set(speaker.tolist())):
        mixed[speaker == s] = rng.permutation(mixed[speaker == s])
    jobs = {'all_clips': (base, y), 'all_clips_with_egemaps': (base+sound, y), 'shuffled_labels': (base, mixed),
            'calm_and_neutral_only': (base, y, np.isin(emotion, ['calm', 'neutral'])), 'angry_only': (base, y, emotion == 'angry'),
            'no_angry_fear_happy': (base, y, ~np.isin(emotion, ['angry', 'fear', 'happy'])), 'whisper_only': (base[:1], y)}
    done = Parallel(n_jobs=args.jobs)(delayed(score)(j[0], j[1], y, speaker, *j[2:]) for j in jobs.values())
    out = dict(zip(jobs, done))
    (ROOT/'docs/speaker_checks.json').write_text(json.dumps(out, indent=1)+'\n', encoding='utf-8')
    print(out)


if __name__ == '__main__':
    main()
