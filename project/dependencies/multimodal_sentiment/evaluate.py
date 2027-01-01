"""Compare audio, text and fused models with repeated, transcript-disjoint cross-validation.

One 155-clip test split moves by several points depending on which clips land in it, so
every clip here is scored by models that never saw its transcript, several times over.
Writes results.json, which figures.py turns into the README graphs.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch
from joblib import Parallel, delayed
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from project.dependencies.multimodal_sentiment.construct_model import build_model, fit, predict_proba, set_seed
from project.dependencies.multimodal_sentiment.train import load_data, load_text, load_votes

# The four-class grouping most IEMOCAP papers report: happy and excited merge, the rest drop.
FOUR = {'angry': 'angry', 'excited': 'happy', 'happy': 'happy', 'neutral': 'neutral', 'sad': 'sad'}
JOBS = max(1, (os.cpu_count() or 2)//2)  # leave room for the rest of the machine
SETTINGS = {'audio': {'dropout': .3, 'weight_decay': 0.}, 'text': {'dropout': .5, 'weight_decay': .01}}


def temperature(probabilities, y):
    """Single scale fitted on validation clips so confidence better matches accuracy."""
    logs = np.log(np.clip(probabilities, 1e-9, 1))

    def loss(t):
        scaled = logs/t
        scaled -= np.logaddexp.reduce(scaled, axis=1, keepdims=True)
        return -scaled[np.arange(len(y)), y].mean()
    return float(minimize_scalar(loss, bounds=(.25, 5), method='bounded').x)


def rescale(probabilities, t):
    scaled = np.log(np.clip(probabilities, 1e-9, 1))/t
    return np.exp(scaled-np.logaddexp.reduce(scaled, axis=1, keepdims=True))


def train_and_score(inputs, y, groups, train, test, classes, seed):
    """Train one network per modality. Early stopping and temperature use clips held
    out of the training fold, never the test fold."""
    torch.set_num_threads(1)  # folds already run in parallel
    inner, held = next(GroupShuffleSplit(n_splits=1, test_size=.15, random_state=seed).split(train, y[train], groups[train]))
    inner, held = train[inner], train[held]
    out, validation = {}, {}
    for name, x in inputs.items():
        set_seed(seed)
        options = SETTINGS[name]
        model = build_model(x[inner], classes, dropout=options['dropout'])
        fit(model, x[inner], y[inner], x[held], y[held], classes, weight_decay=options['weight_decay'])
        out[name], validation[name] = predict_proba(model, x[test]), predict_proba(model, x[held])
    out['fusion'] = (out['audio']+out['text'])/2
    fused = (validation['audio']+validation['text'])/2
    out['fusion_scaled'] = rescale(out['fusion'], temperature(fused, y[held]))
    return out


def cross_validate(inputs, y, groups, classes, repeats, folds=5, grouped=True):
    jobs = []
    for repeat in range(repeats):
        splitter = (StratifiedGroupKFold if grouped else StratifiedKFold)(folds, shuffle=True, random_state=repeat)
        for fold, (train, test) in enumerate(splitter.split(y, y, groups if grouped else None)):
            jobs.append((repeat, fold, train, test))
    results = Parallel(n_jobs=JOBS)(delayed(train_and_score)(inputs, y, groups, train, test, classes, 100*repeat+fold)
                                    for repeat, fold, train, test in jobs)
    runs = [{} for _ in range(repeats)]
    for (repeat, _, _, test), result in zip(jobs, results):
        for name, p in result.items():
            runs[repeat].setdefault(name, np.zeros((len(y), classes)))[test] = p
    return runs


def summarize(y, runs, name):
    predicted = [run[name].argmax(1) for run in runs]
    values = {'accuracy': [accuracy_score(y, p) for p in predicted],
              'balanced_accuracy': [balanced_accuracy_score(y, p) for p in predicted],
              'macro_f1': [f1_score(y, p, average='macro', zero_division=0) for p in predicted]}
    return {k: float(np.mean(v)) for k, v in values.items()}


def group_bootstrap(groups, statistic, draws=2000, seed=0):
    """95% interval that resamples whole transcripts, since repeated lines are not independent."""
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    values = [statistic(np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))]))
              for _ in range(draws)]
    return [float(v) for v in np.percentile(values, [2.5, 97.5])]


def correctness(y, runs, name):
    """Share of repeats in which each clip was classified correctly."""
    return np.mean([run[name].argmax(1) == y for run in runs], axis=0)


def reliability(y, runs, name, bins=10):
    confidence = np.concatenate([run[name].max(1) for run in runs])
    correct = np.concatenate([run[name].argmax(1) == y for run in runs])
    which = np.minimum((confidence*bins).astype(int), bins-1)
    rows = [{'confidence': float(confidence[which == b].mean()), 'accuracy': float(correct[which == b].mean()),
             'share': float((which == b).mean())} for b in range(bins) if (which == b).any()]
    return {'ece': sum(r['share']*abs(r['confidence']-r['accuracy']) for r in rows), 'bins': rows}


def coverage_curve(y, runs, name, levels):
    """Accuracy on the most confident share of clips."""
    curve = []
    for level in levels:
        kept = []
        for run in runs:
            order = np.argsort(-run[name].max(1))[:max(1, round(level*len(y)))]
            kept.append((run[name].argmax(1)[order] == y[order]).mean())
        curve.append(float(np.mean(kept)))
    return curve


def entropy(p):
    return -(p*np.log(np.clip(p, 1e-9, 1))).sum(axis=1)


def learning_curve(inputs, y, groups, classes, shares, repeats):
    jobs = []
    for repeat in range(repeats):
        for fold, (train, test) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=repeat).split(y, y, groups)):
            order = np.random.default_rng(100*repeat+fold).permutation(train)
            for share in shares:
                subset = order[:round(share*len(order))]
                jobs.append((share, subset, test, 100*repeat+fold))
    results = Parallel(n_jobs=JOBS)(delayed(train_and_score)(inputs, y, groups, subset, test, classes, seed)
                                    for _, subset, test, seed in jobs)
    points = {share: [] for share in shares}
    for (share, subset, test, _), result in zip(jobs, results):
        points[share].append((len(subset), (result['fusion'].argmax(1) == y[test]).mean()))
    return [{'clips': int(np.mean([n for n, _ in v])), 'accuracy': float(np.mean([a for _, a in v])),
             'sd': float(np.std([a for _, a in v]))} for v in points.values()]


def study(inputs, y, groups, labels, repeats):
    classes = len(labels)
    runs = cross_validate(inputs, y, groups, classes, repeats)
    correct = {name: correctness(y, runs, name) for name in ('audio', 'text', 'fusion')}
    models = {}
    for name in correct:
        models[name] = summarize(y, runs, name)
        models[name]['accuracy_ci95'] = group_bootstrap(groups, lambda i, c=correct[name]: c[i].mean())
    gain = correct['fusion']-correct['audio']
    matrix = np.mean([confusion_matrix(y, run['fusion'].argmax(1), labels=range(classes), normalize='true') for run in runs], axis=0)
    levels = [round(v, 2) for v in np.linspace(.1, 1, 19)]
    return runs, {'clips': len(y), 'labels': labels, 'majority_accuracy': float(np.bincount(y).max()/len(y)), 'models': models,
                  'fusion_gain_over_audio': {'mean': float(gain.mean()), 'ci95': group_bootstrap(groups, lambda i: gain[i].mean())},
                  'confusion': matrix.tolist(),
                  'calibration': {name: reliability(y, runs, name) for name in ('fusion', 'fusion_scaled')},
                  'coverage': {'levels': levels, 'accuracy': coverage_curve(y, runs, 'fusion_scaled', levels)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path(__file__).parent/'datasets/v2.1.csv')
    parser.add_argument('--output', type=Path, default=ROOT/'docs/results.json')
    parser.add_argument('--repeats', type=int, default=5)
    args = parser.parse_args()

    audio, y, groups, labels = load_data(args.data)
    inputs = {'audio': audio, 'text': load_text(args.data)}
    votes = load_votes(args.data)
    votes = votes/votes.sum(axis=1, keepdims=True)

    runs, eight = study(inputs, y, groups, labels, args.repeats)

    keep = np.array([labels[i] in FOUR for i in y])
    four_labels = sorted(set(FOUR.values()))
    y4 = np.array([four_labels.index(FOUR[labels[i]]) for i in y[keep]])
    _, four = study({k: v[keep] for k, v in inputs.items()}, y4, groups[keep], four_labels, args.repeats)

    # Does the model hesitate where people disagreed?
    human = entropy(votes)
    model = np.mean([entropy(run['fusion']) for run in runs], axis=0)
    between = np.mean([np.abs(run['audio']-run['text']).sum(1)/2 for run in runs], axis=0)
    correct = correctness(y, runs, 'fusion')
    agreement = {}
    for name, signal in (('model_entropy', model), ('audio_text_gap', between), ('error', 1-correct)):
        agreement[name] = {'rho': float(spearmanr(signal, human).statistic),
                           'ci95': group_bootstrap(groups, lambda i, s=signal: spearmanr(s[i], human[i]).statistic)}
    top = votes.max(axis=1)
    bands = []
    for name, low, high in (('split vote', 0, .5), ('majority', .5, .9), ('unanimous', .9, 1.01)):
        mask = (top >= low) & (top < high)
        index = np.flatnonzero(mask)
        bands.append({'band': name, 'clips': int(mask.sum()), 'accuracy': float(correct[mask].mean()),
                      'ci95': group_bootstrap(groups[index], lambda i, c=correct[index]: c[i].mean()),
                      'model_entropy': float(model[mask].mean())})

    leaky = cross_validate(inputs, y, groups, len(labels), args.repeats, grouped=False)
    results = {'protocol': f'{args.repeats}x repeated 5-fold, transcript-disjoint; speakers unknown so NOT speaker-independent',
               'eight_class': eight, 'four_class': four,
               'human_disagreement': {'correlations': agreement, 'bands': bands},
               'random_split': {name: summarize(y, leaky, name) for name in ('audio', 'text', 'fusion')},
               'learning_curve': learning_curve(inputs, y, groups, len(labels), (.15, .3, .5, .75, 1.), max(2, args.repeats//2))}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2)+'\n', encoding='utf-8')
    for name, block in (('8-class', eight), ('4-class', four)):
        print(f"{name}  n={block['clips']}  majority {block['majority_accuracy']:.1%}")
        for m, s in block['models'].items():
            print(f"  {m:<7} acc {s['accuracy']:.1%} [{s['accuracy_ci95'][0]:.1%}, {s['accuracy_ci95'][1]:.1%}]  "
                  f"balanced {s['balanced_accuracy']:.1%}  macro F1 {s['macro_f1']:.1%}")


if __name__ == '__main__':
    main()
