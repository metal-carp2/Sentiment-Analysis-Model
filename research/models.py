"""The two emotion models: a CNN trained from scratch and a fine-tuned WavLM."""
import torch
from torch import nn
from torch.nn import functional as F


class AttentionPool(nn.Module):
    """Weighted mean and spread over time, ignoring padding."""

    def __init__(self, size):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(size, 128), nn.Tanh(), nn.Linear(128, 1))

    def forward(self, x, mask):
        weights = self.score(x).squeeze(-1).masked_fill(~mask, -1e4).softmax(1).unsqueeze(-1)
        mean = (weights*x).sum(1)
        spread = ((weights*(x-mean.unsqueeze(1))**2).sum(1)+1e-6).sqrt()
        return torch.cat([mean, spread], 1)


class Block(nn.Module):
    def __init__(self, inputs, outputs, stride):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False), nn.BatchNorm2d(outputs), nn.ReLU(),
            nn.Conv2d(outputs, outputs, 3, 1, 1, bias=False), nn.BatchNorm2d(outputs))
        self.skip = nn.Sequential(nn.Conv2d(inputs, outputs, 1, stride, bias=False), nn.BatchNorm2d(outputs))

    def forward(self, x):
        return F.relu(self.body(x)+self.skip(x))


class SpectrogramNet(nn.Module):
    """Residual CNN over log-mel frames (batch, time, mels). No pretrained weights."""

    def __init__(self, classes, mels=64, width=32, dropout=.4):
        super().__init__()
        self.blocks = nn.Sequential(Block(1, width, 1), Block(width, width*2, 2), Block(width*2, width*4, 2),
                                    Block(width*4, width*4, (1, 2)))
        size = width*4*(mels//8)
        self.project = nn.Sequential(nn.Linear(size, 256), nn.ReLU(), nn.Dropout(dropout))
        self.pool = AttentionPool(256)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(512, classes))

    def forward(self, x, lengths):
        x = self.blocks(x.unsqueeze(1))
        x = self.project(x.permute(0, 2, 1, 3).flatten(2))
        lengths = torch.div(lengths+3, 4, rounding_mode='floor').clamp(1, x.shape[1])
        mask = torch.arange(x.shape[1], device=x.device)[None] < lengths[:, None]
        return self.head(self.pool(x, mask))


class WavLMClassifier(nn.Module):
    """WavLM with a learned mix of its layers, attention pooling and a small head."""

    def __init__(self, folder, classes, dropout=.2):
        super().__init__()
        from transformers import WavLMModel
        self.encoder = WavLMModel.from_pretrained(folder)
        self.encoder.feature_extractor._freeze_parameters()
        size, layers = self.encoder.config.hidden_size, self.encoder.config.num_hidden_layers+1
        self.mix = nn.Parameter(torch.zeros(layers))
        self.pool = AttentionPool(size)
        self.head = nn.Sequential(nn.Linear(2*size, 256), nn.ReLU(), nn.Dropout(dropout), nn.Linear(256, classes))

    def forward(self, audio, lengths):
        attention = (torch.arange(audio.shape[1], device=audio.device)[None] < lengths[:, None]).long()
        out = self.encoder(audio, attention_mask=attention, output_hidden_states=True)
        x = (torch.stack(out.hidden_states)*self.mix.softmax(0)[:, None, None, None]).sum(0)
        frames = self.encoder._get_feat_extract_output_lengths(lengths).clamp(1, x.shape[1])
        mask = torch.arange(x.shape[1], device=x.device)[None] < frames[:, None]
        return self.head(self.pool(x, mask))
