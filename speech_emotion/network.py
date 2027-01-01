"""The emotion classifier, and how it is written to and read from disk."""
import json
from pathlib import Path
import torch
from torch import nn

WEIGHTS = 'model.pt'


class EmotionNet(nn.Module):
    """Small dense network over utterance-level features.

    Training-set mean and standard deviation are stored as buffers, so a saved
    model always carries the scaling it was trained with. Returns logits.
    """

    def __init__(self, inputs, classes, hidden=64, dropout=.3):
        super().__init__()
        self.config = {'inputs': inputs, 'classes': classes, 'hidden': hidden, 'dropout': dropout}
        self.register_buffer('mean', torch.zeros(inputs))
        self.register_buffer('std', torch.ones(inputs))
        self.layers = nn.Sequential(
            nn.Linear(inputs, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 32), nn.ReLU(), nn.Dropout(.2),
            nn.Linear(32, classes))

    def set_normalization(self, x):
        x = torch.as_tensor(x, dtype=torch.float32)
        self.mean.copy_(x.mean(0))
        self.std.copy_(x.std(0, unbiased=False).clamp_min(1e-6))

    def forward(self, x):
        return self.layers((x - self.mean) / self.std)


def save_bundle(model, folder, metadata):
    folder = Path(folder)
    folder.mkdir(parents=True)
    torch.save({'config': model.config, 'state': model.state_dict()}, folder/WEIGHTS)
    (folder/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n', encoding='utf-8')


def load_network(folder):
    # weights_only keeps a model file from running arbitrary code when loaded.
    saved = torch.load(Path(folder)/WEIGHTS, map_location='cpu', weights_only=True)
    model = EmotionNet(**saved['config'])
    model.load_state_dict(saved['state'])
    return model.eval()
