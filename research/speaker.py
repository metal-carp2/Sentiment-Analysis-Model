"""Frozen encoder and eGeMAPS features on RAVDESS, with and without per-speaker scaling.

Per-speaker scaling uses each actor's unlabelled clips, including test actors. Settings are
compared with cross-validation inside the non-test actors; --test scores the chosen one.
"""
import argparse
import sys
from pathlib import Path
import numpy as np
import torch
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.benchmark import FOLDS
from research.corpora import ALL, RATE, build
from research.training import batches, collate, device, mixed


def encode(data, folder, size=16):
    """Mean and spread over time at every layer: clips x layers x 2*width."""
    from research.models import WavLMClassifier
    model = WavLMClassifier(folder, len(ALL)).to(device()).eval()
    out = [None]*len(data)
    for group in batches([len(c) for c in data], size):
        audio, lengths = collate([data[i] for i in group], 16000)
        with torch.no_grad(), mixed(device()):
            x, mask = model.layers(audio.to(device()), lengths.to(device()))
        x, keep = x.float(), mask[None, :, :, None].float()
        count = keep.sum(2)
        mean = (x*keep).sum(2)/count
        spread = (((x-mean.unsqueeze(2))**2*keep).sum(2)/count).clamp_min(1e-8).sqrt()
        for i, row in zip(group, torch.cat([mean, spread], -1).transpose(0, 1).cpu().numpy()):
            out[i] = row
    return np.stack(out)


def prosody(clips):
    import opensmile
    smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02, feature_level=opensmile.FeatureLevel.Functionals)
    return np.concatenate([smile.process_signal(c, RATE).to_numpy() for c in clips]).astype(np.float32)


def by_speaker(x, speaker):
    out = np.zeros_like(x)
    for s in set(speaker.tolist()):
        m = speaker == s
        out[m] = (x[m]-x[m].mean(0))/(x[m].std(0)+1e-5)
    return out


def predict(x, y, train, test, strength):
    mean, spread = x[train].mean(0), x[train].std(0)+1e-5
    model = LogisticRegression(C=strength, max_iter=300).fit((x[train]-mean)/spread, y[train])
    return model.predict_proba((x[test]-mean)/spread)


def inner(x, y, speaker, fold, strength, parts=4):
    """Accuracy on non-test actors, each scored by a model that did not hear them."""
    test = {f'ravdess:{a:02d}' for a in FOLDS[fold]}
    rest = sorted(set(speaker.tolist())-test)
    p, rows = [], []
    for k in range(parts):
        held = np.isin(speaker, rest[k::parts])
        known = np.isin(speaker, rest) & ~held
        rows.append(np.flatnonzero(held))
        p.append(predict(x, y, np.flatnonzero(known), rows[-1], strength))
    return np.concatenate(rows), np.concatenate(p)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--encoders', nargs='+', default=['wavlm-large', 'hubert-large', 'whisper-large-v3'])
    args = parser.parse_args()
    data = build(args.data)
    keep = np.flatnonzero(data['corpus'] == 'ravdess')
    y, speaker = np.array([ALL.index(e) for e in data['emotion'][keep]]), data['speaker'][keep]
    clips = [data['clips'][i] for i in keep]
    views = {}
    for name in ['egemaps']+args.encoders:
        path = args.data/f'frozen-{name}.npy'
        if not path.exists():
            np.save(path, prosody(clips) if name == 'egemaps' else encode(clips, args.data/name).astype(np.float16))
        x = np.load(path).astype(np.float32)
        if name == 'egemaps':
            views[name] = x
        else:
            n = x.shape[1]
            for label, a, b in (('early', n//6, n//3), ('middle', n//3, 2*n//3), ('late', 2*n//3, n)):
                views[f'{name}:{label}'] = x[:, a:b].mean(1)
    jobs = [(v, s, c, f) for v in views for s in (False, True) for c in ((.03, 1.) if v == 'egemaps' else (.0003, .003)) for f in range(5)]
    ready = {(v, s): by_speaker(views[v], speaker) if s else views[v] for v in views for s in (False, True)}
    done = Parallel(n_jobs=12)(delayed(inner)(ready[v, s], y, speaker, f, c) for v, s, c, f in jobs)
    scores = {}
    for (v, s, c, f), (rows, p) in zip(jobs, done):
        scores.setdefault((v, s, c), []).append((p.argmax(1) == y[rows]).mean())
    for key, values in sorted(scores.items(), key=lambda k: -np.mean(k[1])):
        print(f'{np.mean(values):.3f}', *key, flush=True)


if __name__ == '__main__':
    main()
