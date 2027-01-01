"""Eight-emotion RAVDESS with five actor-disjoint folds.

Three actors inside each training fold are used to pick the epoch. Test actors are scored once.
CREMA-D and TESS are extra training data; they share no speakers with RAVDESS.
"""
import argparse
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.corpora import ALL, build
from research.models import SpectrogramNet, WavLMClassifier
from research.training import augment_audio, augment_mel, device, free_memory, log_mels, logits, train

# Actor folds of Luna-Jimenez et al. 2021.
FOLDS = ((2, 5, 14, 15, 16), (3, 6, 7, 13, 18), (10, 11, 12, 19, 20), (8, 17, 21, 23, 24), (1, 4, 9, 22))


def split(speaker, fold, seed):
    test = {f'ravdess:{a:02d}' for a in FOLDS[fold]}
    rest = sorted({s for s in speaker if s.startswith('ravdess')}-test)
    validation = set(np.random.default_rng(1000*seed+fold).choice(rest, 3, replace=False))
    return test, validation, set(rest)-validation


def wavlm_groups(model, encoder_rate, head_rate=1e-3):
    encoder = [p for p in model.encoder.parameters() if p.requires_grad]
    known = {id(p) for p in model.encoder.parameters()}
    return [{'params': encoder, 'lr': encoder_rate}, {'params': [p for p in model.parameters() if id(p) not in known], 'lr': head_rate}]


def pretrain(args, data, y):
    """Fine-tune WavLM on CREMA-D and TESS first. No RAVDESS clip is used here."""
    name = '' if args.encoder == 'wavlm-base-plus' else f'{args.encoder}-'
    name += 'extra-' if args.extra else ''
    path = args.data/f'stage1-{name}seed{args.seed}.pt'
    if path.exists():
        return path
    voices = sorted({s for s in data['speaker'] if s.startswith('crema')})
    held = set(np.random.default_rng(args.seed).choice(voices, 18, replace=False))
    dev, test = set(sorted(held)[::2]), set(sorted(held)[1::2])
    other = data['corpus'] != 'ravdess'
    pick = lambda mask: np.flatnonzero(mask)
    tr = pick(other & ~np.isin(data['speaker'], list(held)))
    va, te = pick(np.isin(data['speaker'], list(dev))), pick(np.isin(data['speaker'], list(test)))
    torch.manual_seed(args.seed)
    model = WavLMClassifier(args.data/args.encoder, len(ALL)).to(device())
    clips = data['clips']
    train(model, [clips[i] for i in tr], y[tr], [clips[i] for i in va], y[va], epochs=args.stage1_epochs, size=16,
          groups=wavlm_groups(model, args.rate), augment=augment_audio, multiple=16000, seed=args.seed)
    scores = logits(model, [clips[i] for i in te], multiple=16000)
    print(f'CREMA-D, {len(test)} unheard speakers: accuracy {(scores.argmax(1) == y[te]).mean():.3f} on {len(te)} clips', flush=True)
    np.savez(args.data/f'crema-{name}seed{args.seed}.npz', logits=scores, y=y[te], speaker=data['speaker'][te])
    torch.save(model.state_dict(), path)
    del model
    free_memory()
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True, help='Folder with the corpora and WavLM weights')
    parser.add_argument('--model', choices=('cnn', 'wavlm'), required=True)
    parser.add_argument('--encoder', default='wavlm-base-plus', help='Folder name of the WavLM weights inside --data')
    parser.add_argument('--extra', action='store_true', help='Also use EmoDB, MESS and AlbEmo in the first stage')
    parser.add_argument('--refit', action='store_true', help='Train on the validation actors too, for a fixed number of epochs')
    parser.add_argument('--rate', type=float, default=3e-5, help='Learning rate for the WavLM layers')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--stage1-epochs', type=int, default=4)
    parser.add_argument('--folds', type=int, nargs='+', default=list(range(5)))
    parser.add_argument('--only', action='store_true', help='CNN: train on RAVDESS alone')
    args = parser.parse_args()
    data = build(args.data)
    if args.extra:
        more = build(args.data, extra=True)
        keep = np.flatnonzero(np.isin(more['emotion'], ALL))
        data = {k: (data[k]+[more[k][i] for i in keep] if k == 'clips' else np.concatenate([data[k], more[k][keep]])) for k in data}
    y = np.array([ALL.index(e) for e in data['emotion']])
    items = log_mels(data['clips']) if args.model == 'cnn' else data['clips']
    start = pretrain(args, data, y) if args.model == 'wavlm' else None
    if args.model == 'wavlm':  # the other corpora are no longer needed, so let their audio go
        items = [c.copy() if k == 'ravdess' else None for c, k in zip(items, data['corpus'])]
        data.pop('clips')
    kind = args.model if args.encoder == 'wavlm-base-plus' else args.encoder
    tag = f"{kind}{'-only' if args.only else ''}{'-extra' if args.extra else ''}{'-refit' if args.refit else ''}-seed{args.seed}"
    for fold in args.folds:
        out = args.data/f'ravdess-{tag}-fold{fold}.npz'
        if out.exists():
            continue
        test, validation, training = split(data['speaker'], fold, args.seed)
        mask = np.isin(data['speaker'], list(training | validation if args.refit else training))
        if args.model == 'cnn' and not args.only:
            mask |= data['corpus'] != 'ravdess'
        tr, va, te = np.flatnonzero(mask), np.flatnonzero(np.isin(data['speaker'], list(validation))), np.flatnonzero(np.isin(data['speaker'], list(test)))
        assert not {*data['speaker'][tr]} & {*data['speaker'][te]}
        print(f'fold {fold}: train {len(tr)} val {len(va)} test {len(te)}', flush=True)
        torch.manual_seed(args.seed*10+fold)
        take = lambda index: [items[i] for i in index]
        if args.model == 'cnn':
            model = SpectrogramNet(len(ALL)).to(device())
            # Keep RAVDESS at about a third of the loss when it is mixed with larger corpora.
            share = (data['corpus'][tr] == 'ravdess').mean()
            weights = np.where(data['corpus'][tr] == 'ravdess', max(1, .33/share), 1.)
            train(model, take(tr), y[tr], take(va), y[va], epochs=args.epochs or 40, size=32, multiple=50, seed=args.seed,
                  groups=[{'params': model.parameters(), 'lr': 2e-3}], augment=augment_mel, weights=weights/weights.mean())
            score = lambda index: logits(model, take(index), multiple=50)
        else:
            model = WavLMClassifier(args.data/args.encoder, len(ALL))
            model.load_state_dict(torch.load(start, weights_only=True))
            model.to(device())
            train(model, take(tr), y[tr], take(va), y[va], epochs=args.epochs or 10, size=16, multiple=16000, seed=args.seed,
                  groups=wavlm_groups(model, args.rate, 5e-4), augment=augment_audio, keep_best=not args.refit)
            score = lambda index: logits(model, take(index), multiple=16000)
        result, dev = score(te), score(va)
        np.savez(out, logits=result, y=y[te], index=te, val_logits=dev, val_y=y[va], val_index=va)
        print(f'fold {fold} val {(dev.argmax(1) == y[va]).mean():.3f} test {(result.argmax(1) == y[te]).mean():.3f}', flush=True)
        del model
        free_memory()


if __name__ == '__main__':
    main()
