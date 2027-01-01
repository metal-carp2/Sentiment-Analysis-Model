"""Combine the saved RAVDESS fold scores into docs/benchmark.json. Trains nothing."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.metrics import recall

LEVELS = tuple(round(.1*i, 1) for i in range(1, 11))


def softmax(x):
    e = np.exp(x-x.max(1, keepdims=True))
    return e/e.sum(1, keepdims=True)


def load(root, tag, part=''):
    """Probabilities, labels and clip numbers for all five folds, or None if any is missing."""
    paths = [root/f'ravdess-{tag}-fold{f}.npz' for f in range(5)]
    if not all(p.exists() for p in paths):
        return None
    folds = [np.load(p) for p in paths]
    return tuple(np.concatenate(v) for v in zip(*((softmax(f[part+'logits']), f[part+'y'], f[part+'index']) for f in folds)))


def describe(p, y, speaker):
    right = p.argmax(1) == y
    voices = sorted(set(speaker.tolist()))
    by_voice = np.array([right[speaker == v].mean() for v in voices])
    size = np.array([(speaker == v).sum() for v in voices])
    pick = np.random.default_rng(0).integers(0, len(voices), (10000, len(voices)))
    means = (by_voice[pick]*size[pick]).sum(1)/size[pick].sum(1)
    order = np.argsort(-p.max(1), kind='stable')
    return {'clips': len(y), 'accuracy': float(right.mean()), 'recall': recall(y, p.argmax(1), p.shape[1]),
            'ci95': [float(v) for v in np.percentile(means, [2.5, 97.5])], 'by_actor': by_voice.tolist(),
            'coverage': list(LEVELS), 'answered_accuracy': [float(right[order[:round(c*len(y))]].mean()) for c in LEVELS]}


def by_emotion(p, y, names):
    """F1 scores, per-emotion recall, precision and F1, and the confusion matrix (rows are true emotions)."""
    table = np.zeros((len(names), len(names)), int)
    np.add.at(table, (y, p.argmax(1)), 1)
    hit, true, said = np.diag(table), table.sum(1), table.sum(0)
    f1 = 2*hit/np.maximum(true+said, 1)
    return {'macro_f1': float(f1.mean()), 'weighted_f1': float((f1*true).sum()/true.sum()), 'confusion': table.tolist(),
            'emotions': {n: {'clips': int(true[i]), 'recall': float(hit[i]/max(true[i], 1)), 'precision': float(hit[i]/max(said[i], 1)),
                             'f1': float(f1[i])} for i, n in enumerate(names)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    args = parser.parse_args()
    speaker = np.load(args.data/'clips.npz')['speaker']
    runs = {name: [r for s in range(5) if (r := load(args.data, f'{tag}-seed{s}')) is not None]
            for name, tag in (('cnn', 'cnn-only'), ('wavlm', 'wavlm'))}
    out = {}
    for name, found in runs.items():
        if not found:
            continue
        y, index = found[0][1:]
        assert all((r[2] == index).all() for r in found)
        out[name] = {'runs': len(found), 'single_run_accuracy': [float((r[0].argmax(1) == y).mean()) for r in found],
                     **describe(np.mean([r[0] for r in found], 0), y, speaker[index])}
    crema = [np.load(p) for p in sorted(args.data.glob('crema-seed*.npz'))]
    out['crema_six_emotions'] = [{'clips': len(c['y']), 'speakers': len(set(c['speaker'].tolist())),
                                  'accuracy': float((c['logits'].argmax(1) == c['y']).mean())} for c in crema]
    (ROOT/'docs/benchmark.json').write_text(json.dumps(out, indent=1)+'\n', encoding='utf-8')
    for name, r in out.items():
        print(name, r if isinstance(r, list) else {k: r[k] for k in ('runs', 'accuracy', 'ci95', 'recall', 'single_run_accuracy', 'answered_accuracy')})


if __name__ == '__main__':
    main()
