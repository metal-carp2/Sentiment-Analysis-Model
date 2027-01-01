"""Index the speech corpora and load their audio."""
import csv
import zipfile
from pathlib import Path
import numpy as np
import librosa
from joblib import Parallel, delayed

RATE = 16000
SHARED = ('angry', 'disgust', 'fear', 'happy', 'neutral', 'sad')
ALL = SHARED+('surprise', 'calm')
RAVDESS = {'01': 'neutral', '02': 'calm', '03': 'happy', '04': 'sad', '05': 'angry', '06': 'fear', '07': 'disgust', '08': 'surprise'}
CREMA = {'SAD': 'sad', 'ANG': 'angry', 'DIS': 'disgust', 'FEA': 'fear', 'HAP': 'happy', 'NEU': 'neutral'}

EMODB = {'anger': 'angry', 'disgust': 'disgust', 'fear': 'fear', 'happiness': 'happy', 'neutral': 'neutral', 'sadness': 'sad', 'boredom': 'boredom'}
MESS = {'A': 'angry', 'C': 'calm', 'H': 'happy', 'S': 'sad'}
ALBEMO = {**EMODB, 'surprise': 'surprise'}


def table(path):
    with open(path, encoding='utf-8-sig', newline='') as source:
        return list(csv.DictReader(source))


def index_extra(root):
    """EmoDB gold-standard clips, MESS and AlbEmo, in the same form as index()."""
    raw, rows = Path(root)/'raw', []
    emodb = raw/'emodb/emodb_2.0'
    files = {r['file']: r for r in table(emodb/'db.files.csv')}
    for part in ('train', 'test'):
        for r in table(emodb/f'db.emotion.categories.{part}.gold_standard.csv'):
            about = files[r['file']]
            rows.append((emodb/r['file'], 'emodb', f"emodb:{about['speaker']}", f"emodb:{about['transcription']}", EMODB[r['emotion']]))
    for path in sorted((raw/'mess').glob('*.wav')):
        rows.append((path, 'mess', f'mess:{path.stem[1:3]}', f'mess:{path.stem[3:6]}', MESS[path.stem[0]]))
    albemo = raw/'albemo/albemo'
    for r in table(albemo/'manifest.csv'):
        rows.append((albemo/r['filename'], 'albemo', f"albemo:{r['speaker']}", f"albemo:{r['sentence']}", ALBEMO[r['emotion_en']]))
    return rows


def index(root):
    """List (path, corpus, speaker, sentence, emotion). Unzips RAVDESS on first use."""
    root, rows = Path(root), []
    ravdess = root/'audio/ravdess'
    if not ravdess.exists():
        with zipfile.ZipFile(root/'raw/ravdess.zip') as archive:
            archive.extractall(ravdess)
    for path in sorted(ravdess.glob('Actor_*/*.wav')):
        part = path.stem.split('-')
        rows.append((path, 'ravdess', f'ravdess:{part[6]}', f'ravdess:{part[4]}', RAVDESS[part[2]]))
    for path in sorted((root/'audio/AudioWAV').glob('*.wav')):
        part = path.stem.split('_')
        rows.append((path, 'crema', f'crema:{part[0]}', f'crema:{part[1]}', CREMA[part[2]]))
    for path in sorted((root/'raw/tess').glob('*.wav')):
        part = path.stem.split('_')
        # One file is misnamed OA_bite_neutral; both speakers are OAF and YAF.
        speaker = 'OAF' if part[0].startswith('OA') else 'YAF'
        emotion = {'ps': 'surprise'}.get(part[-1].lower(), part[-1].lower())
        rows.append((path, 'tess', f'tess:{speaker}', f'tess:{part[1]}', emotion))
    return rows


def load(path, seconds=6):
    """Mono 16 kHz, silence trimmed, one loudness for every corpus."""
    return prepare(librosa.load(path, sr=RATE, mono=True)[0], seconds)


def prepare(y, seconds=6):
    trimmed, _ = librosa.effects.trim(y, top_db=30)
    y = trimmed if len(trimmed) >= RATE//4 else y
    y = y[:seconds*RATE]
    return (y-y.mean())/(y.std()+1e-7)*.05


def build(root, extra=False):
    """Load everything once and cache it. Returns a dict of arrays plus the clips."""
    cache = Path(root)/('clips-extra.npz' if extra else 'clips.npz')
    if not cache.exists():
        rows = (index_extra if extra else index)(root)
        clips = Parallel(n_jobs=5)(delayed(load)(r[0]) for r in rows)
        good = [i for i, c in enumerate(clips) if len(c) >= RATE//4 and np.isfinite(c).all()]
        lengths = np.array([len(clips[i]) for i in good])
        np.savez(cache, audio=np.concatenate([clips[i] for i in good]).astype(np.float32), lengths=lengths,
                 name=np.array([rows[i][0].name for i in good]),
                 **{key: np.array([rows[i][k] for i in good]) for k, key in enumerate(('corpus', 'speaker', 'sentence', 'emotion'), 1)})
        print(f'{len(rows)-len(good)} unusable clips dropped')
    data = dict(np.load(cache, allow_pickle=False))
    ends = np.cumsum(data['lengths'])
    data['clips'] = np.split(data.pop('audio'), ends[:-1])
    return data


if __name__ == '__main__':
    import collections
    import sys
    data = build(sys.argv[1], '--extra' in sys.argv)
    for corpus in dict.fromkeys(data['corpus'].tolist()):
        mask = data['corpus'] == corpus
        print(corpus, mask.sum(), 'clips', len(set(data['speaker'][mask])), 'speakers',
              f"{data['lengths'][mask].mean()/RATE:.1f}s mean", dict(collections.Counter(data['emotion'][mask].tolist())))
