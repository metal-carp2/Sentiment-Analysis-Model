"""Model construction and the training loop shared by train.py, train_corpus.py and evaluate.py."""
import copy
import random
import numpy as np
import torch
from torch.nn import functional as F
from speech_emotion.network import EmotionNet


def build_model(x_train, classes, hidden=64, dropout=.3):
    model = EmotionNet(x_train.shape[1], classes, hidden, dropout)
    model.set_normalization(x_train)
    return model


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def class_weights(y, classes):
    """Square-root inverse frequency: helps rare emotions without letting them dominate."""
    counts = np.bincount(y, minlength=classes)
    return torch.tensor(np.sqrt(len(y)/(classes*np.maximum(counts, 1))), dtype=torch.float32)


def predict_proba(model, x):
    model.eval()
    with torch.no_grad():
        return model(torch.as_tensor(x, dtype=torch.float32)).softmax(1).numpy()


def fit(model, x, y, x_val, y_val, classes, *, epochs=120, patience=15, lr=1e-3, weight_decay=0., batch_size=32):
    """Train with early stopping on validation loss and restore the best weights."""
    x, x_val = (torch.as_tensor(a, dtype=torch.float32) for a in (x, x_val))
    weights = class_weights(y, classes)
    y, y_val = (torch.as_tensor(a, dtype=torch.long) for a in (y, y_val))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    history, best, best_state, steps = [], float('inf'), None, 0
    for epoch in range(epochs):
        model.train()
        total = 0.
        for batch in torch.randperm(len(x)).split(batch_size):
            # Weight each example, then take the plain mean.
            losses = F.cross_entropy(model(x[batch]), y[batch], reduction='none')
            loss = (losses*weights[y[batch]]).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            steps += 1
            total += loss.item()*len(batch)
        model.eval()
        with torch.no_grad():
            logits = model(x_val)
            val_loss = F.cross_entropy(logits, y_val).item()
            val_accuracy = (logits.argmax(1) == y_val).float().mean().item()
        history.append({'loss': total/len(x), 'val_loss': val_loss, 'val_accuracy': val_accuracy})
        if val_loss < best:
            best, best_state, best_epoch = val_loss, copy.deepcopy(model.state_dict()), epoch
        elif epoch-best_epoch >= patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    return {'epochs': len(history), 'optimizer_steps': steps, 'history': history}
