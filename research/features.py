"""Frozen WavLM features for every clip: mean and spread over time at each layer."""
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.corpora import build
from research.training import batches, collate, device


def extract(root, size=16, extra=False):
    from transformers import WavLMModel
    path = Path(root)/('wavlm-features-extra.npy' if extra else 'wavlm-features.npy')
    if path.exists():
        return np.load(path, mmap_mode='r')
    clips = build(root, extra)['clips']
    model = WavLMModel.from_pretrained(Path(root)/'wavlm-base-plus').to(device()).eval()
    out = None
    for group in batches([len(c) for c in clips], size):
        audio, lengths = collate([clips[i] for i in group], 8000)
        with torch.no_grad():
            mask = (torch.arange(audio.shape[1])[None] < lengths[:, None]).long()
            hidden = torch.stack(model(audio.to(device()), attention_mask=mask.to(device()), output_hidden_states=True).hidden_states, 1)
            frames = model._get_feat_extract_output_lengths(lengths).clamp(1, hidden.shape[2])
            keep = (torch.arange(hidden.shape[2])[None] < frames[:, None]).to(hidden)[:, None, :, None]
            count = keep.sum(2)
            mean = (hidden*keep).sum(2)/count
            spread = (((hidden-mean.unsqueeze(2))**2*keep).sum(2)/count).clamp_min(1e-8).sqrt()
        part = torch.cat([mean, spread], -1).cpu().numpy().astype(np.float16)
        if out is None:
            out = np.zeros((len(clips),)+part.shape[1:], np.float16)
        out[group] = part
    np.save(path, out)
    return out


if __name__ == '__main__':
    print(extract(sys.argv[1], extra='--extra' in sys.argv).shape)
