"""Score the saved RAVDESS ensemble on phone-quality audio. Writes docs/phone.json.

Each clip is cut to the 300-3400 Hz phone band at 8 kHz and passed through 8-bit mu-law, the
G.711 format used on phone lines. Packet loss, echo and background noise are not simulated.
The mix of models comes from docs/speaker.json, so nothing is chosen here.
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
from scipy.signal import butter, resample_poly, sosfiltfilt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.benchmark import FOLDS
from research.corpora import ALL, RATE, build
from research.ensemble import ENCODERS, views
from research.speaker import by_speaker, encode, predict
from research.summarize import describe

BAND = butter(4, (300, 3400), 'bandpass', fs=8000, output='sos')


def phone(clip):
    """16 kHz clip as it would sound after a G.711 phone line, back at 16 kHz."""
    x = sosfiltfilt(BAND, resample_poly(clip.astype(np.float64), 1, 2))
    peak = max(np.abs(x).max(), 1e-9)
    x = x/peak*.5
    code = np.round((np.sign(x)*np.log1p(255*np.abs(x))/np.log(256)+1)*127.5)/127.5-1
    x = np.sign(code)*np.expm1(np.abs(code)*np.log(256))/255*peak/.5
    return resample_poly(x, 2, 1)[:len(clip)].astype(np.float32)


def fit(train_x, test_x, y, test, strength):
    return predict(np.concatenate([train_x[~test], test_x[test]]), np.concatenate([y[~test], y[test]]),
                   np.arange((~test).sum()), np.arange((~test).sum(), len(y)), strength)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=12)
    args = parser.parse_args()
    data = build(args.data)
    keep = np.flatnonzero(data['corpus'] == 'ravdess')
    y, speaker = np.array([ALL.index(e) for e in data['emotion'][keep]]), data['speaker'][keep]
    out = args.data/'phone'
    out.mkdir(exist_ok=True)
    clips = None
    for name in ('egemaps',)+ENCODERS:
        path = out/f'frozen-{name}.npy'
        if not path.exists():
            clips = clips or Parallel(n_jobs=args.jobs)(delayed(phone)(data['clips'][i]) for i in keep)
            if name == 'egemaps':
                from research.speaker import prosody
                np.save(path, prosody(clips))
            else:
                np.save(path, encode(clips, args.data/name).astype(np.float16))
            print('saved', name, flush=True)
    sound = {'studio': views(args.data), 'phone': views(out)}
    saved = json.loads((ROOT/'docs/speaker.json').read_text(encoding='utf-8'))
    results = {}
    for mode in ('none', 'speaker'):
        source = {k: {n: by_speaker(x, speaker) for n, x in v.items()} if mode == 'speaker' else v for k, v in sound.items()}
        mixes = [[m.rsplit(' C=', 1) for m in mix] for mix in saved[mode]['mix']]
        for train, heard in (('studio', 'studio'), ('studio', 'phone'), ('phone', 'phone')):
            need = sorted({(v, c, f) for f, mix in enumerate(mixes) for v, c in mix})
            tests = [np.isin(speaker, [f'ravdess:{a:02d}' for a in fold]) for fold in FOLDS]
            done = dict(zip(need, Parallel(n_jobs=args.jobs)(
                delayed(fit)(source[train][v], source[heard][v], y, tests[f], float(c)) for v, c, f in need)))
            p = np.zeros((len(y), len(ALL)))
            for f, mix in enumerate(mixes):
                p[tests[f]] = np.mean([done[v, c, f] for v, c in mix], 0)
            r = describe(p, y, speaker)
            results[f'{mode}:{train}->{heard}'] = {k: r[k] for k in ('accuracy', 'recall', 'ci95')}
            print(mode, train, '->', heard, round(r['accuracy'], 4), np.round(r['ci95'], 3), flush=True)
    (ROOT/'docs/phone.json').write_text(json.dumps(results, indent=1)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
