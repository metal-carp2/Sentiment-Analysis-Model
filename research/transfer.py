"""Does a confidence cut-off chosen on known corpora hold on an unseen one?

Implements docs/protocol.md. Writes docs/transfer.json.
"""
import argparse
import json
import os
import sys
from pathlib import Path
import librosa
import numpy as np
import torch
from joblib import Parallel, delayed
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.corpora import RATE, SHARED, build
from research.features import extract
from research.metrics import calibration_error, keep_promises, normalized_aurc, recall

CORPORA = ('ravdess', 'crema', 'tess')


def mfcc(clip):
    x = librosa.feature.mfcc(y=clip, sr=RATE, n_mfcc=40)
    return np.concatenate([x.mean(1), x.std(1)]).astype(np.float32)


def probe(x, y, x_val, y_val, seed, epochs=60, patience=8):
    """Small network on fixed features, with early stopping on unheard source speakers."""
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Dropout(.2), nn.Linear(x.shape[1], 256), nn.ReLU(), nn.Dropout(.5), nn.Linear(256, len(SHARED)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=.05)
    counts = np.bincount(y, minlength=len(SHARED))
    weight = torch.tensor(len(y)/(len(SHARED)*np.maximum(counts, 1)), dtype=torch.float32)
    x, y, x_val, y_val = torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(x_val), torch.from_numpy(y_val)
    best, state, wait = float('inf'), None, 0
    for _ in range(epochs):
        model.train()
        for batch in torch.randperm(len(x)).split(64):
            loss = F.cross_entropy(model(x[batch]), y[batch], weight=weight)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            loss = F.cross_entropy(model(x_val), y_val).item()
        if loss < best:
            best, wait, state = loss, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait == patience:
                break
    model.load_state_dict(state)
    return model


def score(model, x):
    with torch.no_grad():
        return model(torch.from_numpy(x)).softmax(1).numpy()


def scale_by(x, rows, corpus, per_corpus):
    """Standardize with training rows, or per corpus using that corpus's own unlabelled clips."""
    if not per_corpus:
        return ((x-x[rows].mean(0))/(x[rows].std(0)+1e-6)).astype(np.float32)
    out = np.zeros_like(x, dtype=np.float32)
    for name in set(corpus.tolist()):
        mask = corpus == name
        out[mask] = (x[mask]-x[mask].mean(0))/(x[mask].std(0)+1e-6)
    return out


def divide(speaker, corpus, sources, seed):
    """Split source speakers 60/10/15/15. Corpora with under four speakers stay in training."""
    rng = np.random.default_rng(seed)
    parts = {'train': [], 'stop': [], 'calibration': [], 'home': []}
    for name in sources:
        voices = sorted(set(speaker[corpus == name].tolist()))
        if len(voices) < 4:
            parts['train'] += voices
            continue
        voices = [voices[i] for i in rng.permutation(len(voices))]
        a, b = max(1, round(.1*len(voices))), max(1, round(.15*len(voices)))
        parts['stop'] += voices[:a]
        parts['calibration'] += voices[a:a+b]
        parts['home'] += voices[a+b:a+2*b]
        parts['train'] += voices[a+2*b:]
    return {k: np.flatnonzero(np.isin(speaker, v)) for k, v in parts.items()}


def outcome(p, y):
    return p.max(1), p.argmax(1) == y


def crossed_scores(x, y, speaker, corpus, parts, sources, per_corpus, seed):
    """Score each source with a model trained only on the other source."""
    pooled = []
    known = np.concatenate([parts['train'], parts['stop'], parts['calibration']])
    for held in sources:
        train = known[corpus[known] != held]
        voices = sorted(set(speaker[train].tolist()))
        if len(voices) >= 4:
            stop = set(np.random.default_rng(seed).choice(voices, max(1, round(.1*len(voices))), replace=False).tolist())
            mask = np.isin(speaker[train], list(stop))
        else:  # two speakers: stop on a random tenth of clips
            mask = np.random.default_rng(seed).random(len(train)) < .1
        fitted = train[~mask]
        z = scale_by(x, fitted, corpus, per_corpus)
        model = probe(z[fitted], y[fitted], z[train[mask]], y[train[mask]], seed)
        test = known[corpus[known] == held]
        pooled.append(outcome(score(model, z[test]), y[test]))
    return tuple(np.concatenate(v) for v in zip(*pooled)), pooled


def describe(p, y):
    confidence, correct = outcome(p, y)
    return {'clips': len(y), 'accuracy': float(correct.mean()), 'recall': recall(y, p.argmax(1), len(SHARED)),
            'calibration_error': calibration_error(confidence, correct), 'confidence': float(confidence.mean()),
            'normalized_aurc': normalized_aurc(confidence, correct)}


def run(x, y, speaker, corpus, target, per_corpus, seed):
    torch.set_num_threads(1)
    sources = [c for c in CORPORA if c != target]
    parts = divide(speaker, corpus, sources, seed)
    away = np.flatnonzero(corpus == target)
    z = scale_by(x, parts['train'], corpus, per_corpus)
    model = probe(z[parts['train']], y[parts['train']], z[parts['stop']], y[parts['stop']], seed)
    p = {k: score(model, z[rows]) for k, rows in (('calibration', parts['calibration']), ('home', parts['home']), ('away', away))}
    home_cal = outcome(p['calibration'], y[parts['calibration']])
    crossed, _ = crossed_scores(x, y, speaker, corpus, parts, sources, per_corpus, seed)
    home_test, away_test = outcome(p['home'], y[parts['home']]), outcome(p['away'], y[away])
    return {'target': target, 'per_corpus': per_corpus, 'seed': seed,
            'home': describe(p['home'], y[parts['home']]), 'away': describe(p['away'], y[away]),
            'promises': {'home_cutoff_home_test': keep_promises(home_cal, home_test), 'home_cutoff_away': keep_promises(home_cal, away_test),
                         'crossed_cutoff_away': keep_promises(crossed, away_test), 'crossed_cutoff_home_test': keep_promises(crossed, home_test)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=ROOT/'docs/transfer.json')
    parser.add_argument('--seeds', type=int, default=5)
    args = parser.parse_args()
    data = build(args.data)
    keep = np.isin(data['emotion'], SHARED)
    y = np.array([SHARED.index(e) for e in data['emotion'][keep]])
    speaker, corpus = data['speaker'][keep], data['corpus'][keep]
    deep = np.asarray(extract(args.data)[keep], dtype=np.float32)
    clips = [c for c, k in zip(data['clips'], keep) if k]
    features = {'wavlm': deep[:, 1:].mean(1), 'mfcc': np.stack(Parallel(n_jobs=5)(delayed(mfcc)(c) for c in clips))}
    jobs = [(name, target, per_corpus, seed) for name in features for target in CORPORA for per_corpus in (False, True) for seed in range(args.seeds)]
    workers = max(1, (os.cpu_count() or 2)//2)
    rows = Parallel(n_jobs=workers)(delayed(run)(features[n], y, speaker, corpus, t, p, s) for n, t, p, s in jobs)
    for row, job in zip(rows, jobs):
        row['features'] = job[0]
    args.output.write_text(json.dumps(rows, indent=1)+'\n', encoding='utf-8')
    for name in features:
        for per_corpus in (False, True):
            print(f'\n{name}, per-corpus scaling {per_corpus}')
            for target in CORPORA:
                here = [r for r in rows if (r['features'], r['target'], r['per_corpus']) == (name, target, per_corpus)]
                mean = lambda f: np.mean([f(r) for r in here])
                print(f"  {target:<8} recall home {mean(lambda r: r['home']['recall']):.2f} away {mean(lambda r: r['away']['recall']):.2f}"
                      f" | ece {mean(lambda r: r['home']['calibration_error']):.2f} -> {mean(lambda r: r['away']['calibration_error']):.2f}"
                      f" | naurc {mean(lambda r: r['home']['normalized_aurc']):.2f} -> {mean(lambda r: r['away']['normalized_aurc']):.2f} | gap/coverage "
                      + '  '.join(f"{k} {mean(lambda r: r['promises'][k]['gap']):.3f}/{mean(lambda r: r['promises'][k]['coverage']):.2f}" for k in here[0]['promises']))


if __name__ == '__main__':
    main()
