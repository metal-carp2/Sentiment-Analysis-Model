"""Recording to emotion scores: the first 21 layers of Whisper large-v3 and a small classifier."""
import ctypes
import gc
import json
import math
import os
import struct
import sys
import urllib.request
from contextlib import contextmanager
from pathlib import Path
import librosa
import numpy as np

os.environ.setdefault('USE_TF', '0')  # an old TensorFlow install can break transformers
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.corpora import ALL, RATE, prepare
from research.models import WavLMClassifier

WEIGHTS = 'https://huggingface.co/openai/whisper-large-v3/resolve/06f233fe06e710322aca913c1bc4249a0d71fce1/model.safetensors'
LAYERS = range(11, 22)  # the middle third, as in research/speaker.py
CACHE = Path.home()/'.cache/speech-emotion'


def wanted(name):
    """Only the input layers and the encoder layers the classifier reads."""
    part = name.split('.')
    return part[:2] == ['model', 'encoder'] and (part[2] in ('conv1', 'conv2', 'embed_positions') or part[2] == 'layers' and int(part[3]) < LAYERS[-1])


def download(progress=lambda share: None):
    """Fetch 841 MB of the 3.1 GB Whisper file, once, and keep it as a smaller file."""
    path = CACHE/'whisper-large-v3-first-21.safetensors'
    if path.exists():
        return path

    def fetch(start, end):
        request = urllib.request.Request(WEIGHTS, headers={'Range': f'bytes={start}-{end-1}'})
        reply = urllib.request.urlopen(request, timeout=60)
        if reply.status != 206:
            raise OSError('The server ignored the request for part of the file.')
        return reply

    size = struct.unpack('<Q', fetch(0, 8).read())[0]
    header = json.loads(fetch(8, 8+size).read())
    tensors = sorted(((k, v) for k, v in header.items() if wanted(k)), key=lambda t: t[1]['data_offsets'])
    small, place, ranges = {}, 0, []
    for name, about in tensors:
        start, end = about['data_offsets']
        small[name.removeprefix('model.encoder.')] = {**about, 'data_offsets': [place, place+end-start]}
        place += end-start
        if ranges and ranges[-1][1] == start:
            ranges[-1][1] = end
        else:
            ranges.append([start, end])
    CACHE.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix('.partial')
    with open(partial, 'wb') as out:
        text = json.dumps(small).encode()
        out.write(struct.pack('<Q', len(text))+text)
        done = 0
        for start, end in ranges:
            with fetch(8+size+start, 8+size+end) as source:
                while block := source.read(1 << 20):
                    out.write(block)
                    done += len(block)
                    progress(done/place)
    if done != place:
        partial.unlink()
        raise OSError('The download was cut short. Try again.')
    partial.replace(path)
    forget(path)
    return path


def forget(path):
    """Ask Linux to drop its cached copy of a file, which can count towards a memory limit."""
    if hasattr(os, 'posix_fadvise'):
        with open(path, 'rb') as file:
            os.fsync(file.fileno())
            os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


@contextmanager
def only(model):
    """Use a model, then free its memory. The demo holds one model at a time to fit a small server."""
    try:
        yield model
    finally:
        model.close()
        gc.collect()
        if sys.platform == 'linux':
            ctypes.CDLL('libc.so.6').malloc_trim(0)  # hand freed memory back to the system


class Listener:
    """Mean and spread over time of Whisper's middle layers, 2,560 numbers per phrase.

    The weights stay on disk in half precision. Each layer is copied into one full-precision layer
    when its turn comes, so this needs far less memory than loading the whole encoder.
    """
    log_mel = WavLMClassifier.log_mel

    def __init__(self, path):
        from transformers import WhisperConfig, WhisperFeatureExtractor
        from transformers.models.whisper.modeling_whisper import WhisperEncoderLayer
        config = WhisperConfig(d_model=1280, encoder_attention_heads=20, encoder_ffn_dim=5120, attn_implementation='sdpa')
        self.path = path
        with open(path, 'rb') as source:
            size = struct.unpack('<Q', source.read(8))[0]
            self.index = {k: (v['shape'], 8+size+v['data_offsets'][0]) for k, v in json.loads(source.read(size)).items()}
        self.layer = WhisperEncoderLayer(config).eval()
        self.front = {n: self.tensor(n).float() for n in self.index if not n.startswith('layers.')}
        self.places = self.front['embed_positions.weight'][:300]
        self.bank = torch.tensor(WhisperFeatureExtractor(feature_size=128).mel_filters, dtype=torch.float32)

    def tensor(self, name):
        shape, start = self.index[name]
        return torch.from_numpy(np.fromfile(self.path, np.float16, math.prod(shape), offset=start).reshape(shape))

    def close(self):
        self.layer = self.front = self.places = None

    @torch.inference_mode()
    def __call__(self, phrases, progress=lambda share: None):
        rows = []
        for i, phrase in enumerate(phrases):
            audio = torch.zeros(1, 6*RATE)
            audio[0, :len(phrase)] = torch.from_numpy(phrase)
            x = self.log_mel(audio)
            x = F.gelu(F.conv1d(x, self.front['conv1.weight'], self.front['conv1.bias'], padding=1))
            x = F.gelu(F.conv1d(x, self.front['conv2.weight'], self.front['conv2.bias'], stride=2, padding=1))
            x = x.transpose(1, 2)+self.places
            real, found = math.ceil(len(phrase)/320), []
            for k in range(LAYERS[-1]):
                for name, value in self.layer.named_parameters():
                    value.copy_(self.tensor(f'layers.{k}.{name}'))
                x = self.layer(x, None, None)[0]
                if k+1 in LAYERS:
                    heard = x[0, :real]
                    found.append(torch.cat([heard.mean(0), heard.var(0, correction=0).clamp_min(1e-8).sqrt()]))
                progress((i+(k+1)/LAYERS[-1])/len(phrases))
            rows.append(torch.stack(found).mean(0).numpy())
        forget(self.path)
        return np.stack(rows)


def phrases(audio, pause=.5, longest=6., shortest=.6):
    """Cut a 16 kHz recording at its pauses. Returns (start, end) seconds and the prepared clips."""
    if len(audio) < shortest*RATE or np.abs(audio).max() < 2e-3:
        return [], []
    # Compare with the quiet parts of the recording, not its loudest shout, or soft lines are lost.
    level = librosa.feature.rms(y=audio, frame_length=1024, hop_length=256)[0]
    floor = np.percentile(level, 10)
    loud = level > max(3*floor, .003*level.max(), 1e-3) if floor < .1*level.max() else level > 0
    edges = np.flatnonzero(np.diff(np.concatenate([[0], loud, [0]])))*256
    spans = []
    for start, end in edges.reshape(-1, 2).clip(0, len(audio)):
        if spans and start-spans[-1][1] < pause*RATE:
            spans[-1][1] = int(end)
        else:
            spans.append([int(start), int(end)])
    times, clips = [], []
    for start, end in spans:
        if end-start < shortest*RATE:
            continue
        edges = np.linspace(start, end, math.ceil((end-start)/(longest*RATE))+1).astype(int)
        for a, b in zip(edges, edges[1:]):
            times.append((a/RATE, b/RATE))
            clips.append(prepare(audio[a:b]).astype(np.float32))
    return times, clips


class Judge:
    """Emotion scores that adapt to one speaker while they talk, from the first phrase on.

    Averaging a caller's phrases to find their normal voice goes wrong when most of them share one
    mood. So each phrase first gives up what its guessed emotion usually adds, and only the rest
    counts as the speaker's own voice. Guesses and voice are then refined together.
    """

    def __init__(self, saved=ROOT/'demo/emotions.npz'):
        if not isinstance(saved, dict):
            with np.load(saved) as file:
                saved = {k: file[k] for k in file.files}
        self.saved = saved
        self.prior, self.rounds, self.trust = saved['settings']

    def units(self, x):
        return (x-self.saved['centre'])/self.saved['typical']

    def score(self, u, kind):
        z = u @ self.saved[f'{kind}_weight'].T+self.saved[f'{kind}_bias']
        p = np.exp(z-z.max(1, keepdims=True))
        return p/p.sum(1, keepdims=True)

    def stranger(self, x):
        """Each phrase on its own, knowing nothing about the speaker."""
        return self.score(self.units(x), 'stranger')

    def __call__(self, x):
        """Every phrase heard so far from one speaker, each scored with all of them in mind."""
        u, count = self.units(x), len(x)
        first = p = self.score(u, 'stranger')
        share = count/(count+self.trust)
        for _ in range(int(self.rounds)):
            voice = (u-p @ self.saved['emotions']).mean(0)*count/(count+self.prior)
            p = share*self.score(u-voice, 'adapted')+(1-share)*first
        return p
