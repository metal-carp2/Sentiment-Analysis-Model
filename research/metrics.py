"""Confidence metrics used by the unseen-corpus study."""
import numpy as np

PROMISES = tuple(round(.6+.05*i, 2) for i in range(8))


def recall(y, predicted, classes):
    """Unweighted average recall over the classes present."""
    return float(np.mean([(predicted[y == c] == c).mean() for c in range(classes) if (y == c).any()]))


def calibration_error(confidence, correct, bins=10):
    which = np.minimum((confidence*bins).astype(int), bins-1)
    return float(sum((which == b).mean()*abs(confidence[which == b].mean()-correct[which == b].mean())
                     for b in range(bins) if (which == b).any()))


def aurc(confidence, correct):
    """Area under the risk-coverage curve; ties are broken at random but repeatably."""
    order = np.lexsort((np.random.default_rng(0).random(len(correct)), -confidence))
    return float((np.cumsum(~correct[order])/np.arange(1, len(correct)+1)).mean())


def normalized_aurc(confidence, correct):
    """0 means confidence ranks every error last, 1 means no better than chance."""
    correct = correct.astype(bool)
    best = aurc(correct.astype(float), correct)
    risk = 1-correct.mean()
    return float((aurc(confidence, correct)-best)/(risk-best)) if risk > best else 0.


def cutoff(confidence, correct, promise, least=20, weight=None):
    """Lowest cut-off whose accepted calibration clips reach the promised accuracy.

    Returns infinity, meaning never answer, if no cut-off keeps the promise. Weights let
    corpora of different sizes count equally.
    """
    order = np.argsort(-confidence, kind='stable')
    ranked = confidence[order]
    w = np.ones(len(order)) if weight is None else weight[order]
    accuracy = np.cumsum(correct[order]*w)/np.cumsum(w)
    last_of_tie = np.append(ranked[1:] != ranked[:-1], True)
    good = np.flatnonzero((accuracy >= promise) & last_of_tie & (np.arange(1, len(order)+1) >= least))
    return float(ranked[good[-1]]) if len(good) else float('inf')


def keep_promises(calibration, target, promises=PROMISES):
    """calibration and target are (confidence, correct) pairs; calibration may add weights."""
    rows = []
    for promise in promises:
        accepted = target[0] >= cutoff(*calibration[:2], promise, weight=calibration[2] if len(calibration) > 2 else None)
        delivered = float(target[1][accepted].mean()) if accepted.any() else None
        rows.append({'promise': promise, 'delivered': delivered, 'coverage': float(accepted.mean()),
                     'gap': max(0., promise-delivered) if delivered is not None else 0.})
    return {'gap': float(np.mean([r['gap'] for r in rows])), 'coverage': float(np.mean([r['coverage'] for r in rows])), 'rows': rows}


def kept_coverage(result, slack=.02):
    """Share of clips answered, counting only promises that were kept."""
    return float(np.mean([r['coverage'] if r['delivered'] is not None and r['delivered'] >= r['promise']-slack else 0.
                          for r in result['rows']]))
