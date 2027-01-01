"""Batching, augmentation and the training loop for both models."""
import math
import time
import librosa
import numpy as np
import torch
from joblib import Parallel, delayed
from torch.nn import functional as F
from .corpora import RATE


def device():
    return 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'


def free_memory():
    """MPS keeps buffers for every batch shape it has seen, which can outgrow RAM."""
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def mixed(place):
    """Half precision on NVIDIA cards, full precision elsewhere."""
    return torch.autocast('cuda', torch.bfloat16, enabled=torch.device(place).type == 'cuda')


def log_mel(clip, mels=64):
    """Log-mel frames, scaled per clip so recording level and channel matter less."""
    power = librosa.feature.melspectrogram(y=clip, sr=RATE, n_fft=400, hop_length=160, n_mels=mels)
    x = np.log(power+1e-6).T.astype(np.float32)
    return (x-x.mean(0))/(x.std()+1e-5)


def log_mels(clips):
    return Parallel(n_jobs=5)(delayed(log_mel)(c) for c in clips)


def batches(lengths, size, rng=None):
    """Group clips of similar length to cut padding; shuffled when rng is given."""
    order = np.argsort(lengths, kind='stable')
    if rng is not None:
        order = np.argsort(np.asarray(lengths)*rng.uniform(.85, 1.15, len(lengths)))
    groups = [order[i:i+size] for i in range(0, len(order), size)]
    if rng is not None:
        rng.shuffle(groups)
    return groups


def collate(items, multiple):
    """Pad to a multiple so the GPU sees few distinct shapes."""
    lengths = [len(i) for i in items]
    longest = math.ceil(max(lengths)/multiple)*multiple
    out = np.zeros((len(items), longest)+items[0].shape[1:], np.float32)
    for row, item in zip(out, items):
        row[:len(item)] = item
    return torch.from_numpy(out), torch.tensor(lengths)


def augment_audio(clip, rng):
    """Speed, loudness, noise and a tilt of the spectrum, roughly what a new microphone does."""
    if rng.random() < .5:
        speed = rng.uniform(.9, 1.1)
        clip = np.interp(np.arange(0, len(clip)-1, speed), np.arange(len(clip)), clip)
    if rng.random() < .3:
        clip = clip+rng.normal(size=len(clip))*clip.std()*10**(-rng.uniform(10, 30)/20)
    if rng.random() < .3:
        clip = np.append(clip[:1], clip[1:]-rng.uniform(-.5, .5)*clip[:-1])
    return (clip/(np.std(clip)+1e-7)*.05*rng.uniform(.7, 1.4)).astype(np.float32)


def augment_mel(x, rng):
    """SpecAugment: blank out bands of time and frequency."""
    x = x.copy()
    for _ in range(2):
        width = rng.integers(0, 12)
        start = rng.integers(0, x.shape[1]-width)
        x[:, start:start+width] = 0
        width = rng.integers(0, max(2, len(x)//6))
        start = rng.integers(0, len(x)-width)
        x[start:start+width] = 0
    return np.roll(x, rng.integers(-3, 4), axis=1)


def logits(model, items, size=16, multiple=1):
    model.eval()
    place = next(model.parameters()).device
    out = None
    with torch.no_grad(), mixed(place):
        for group in batches([len(i) for i in items], size):
            x, lengths = collate([items[i] for i in group], multiple)
            part = model(x.to(place), lengths.to(place)).float().cpu().numpy()
            if out is None:
                out = np.zeros((len(items), part.shape[1]), np.float32)
            out[group] = part
    free_memory()
    return out


def train(model, items, y, val_items, y_val, *, epochs, size, groups, augment=None, multiple=1, smoothing=.1,
          weights=None, seed=0, log=print, keep_best=True):
    """groups is a list of AdamW parameter groups. Keeps the epoch with the best validation recall."""
    place = next(model.parameters()).device
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    optimizer = torch.optim.AdamW(groups, weight_decay=.01)
    total, step = epochs*math.ceil(len(items)/size), 0
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s+1)/(.1*total), max(.02, .5*(1+math.cos(math.pi*max(0, s/total-.1)/.9)))))
    y = torch.as_tensor(np.asarray(y))
    weights = None if weights is None else torch.as_tensor(weights, dtype=torch.float32)
    best, best_state = -1, None
    for epoch in range(epochs):
        model.train()
        start, running = time.time(), 0.
        for group in batches([len(i) for i in items], size, rng):
            chosen = [items[i] if augment is None else augment(items[i], rng) for i in group]
            x, lengths = collate(chosen, multiple)
            with mixed(place):
                scores = model(x.to(place), lengths.to(place))
            loss = F.cross_entropy(scores.float(), y[group].to(place), label_smoothing=smoothing, reduction='none')
            if weights is not None:
                loss = loss*weights[group].to(place)
            loss = loss.mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            schedule.step()
            running += loss.item()*len(group)
            step += 1
            if step % 5 == 0:
                free_memory()
        predicted = logits(model, val_items, multiple=multiple).argmax(1)
        score = float(np.mean([(predicted[y_val == c] == c).mean() for c in np.unique(y_val)]))
        log(f'  epoch {epoch+1}/{epochs} loss {running/len(items):.3f} val recall {score:.3f} ({time.time()-start:.0f}s)', flush=True)
        if score > best or not keep_best:
            best, best_state = score, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return best
