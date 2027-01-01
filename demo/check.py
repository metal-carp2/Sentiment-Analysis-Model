"""Check that the demo's trimmed Whisper gives the same features as the study."""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from demo.agent import CALLERS
from demo.voice import ALL, Judge, Listener, download
from research.corpora import load


def main():
    files = [ROOT/'samples/callers'/c[0] for c in CALLERS]
    judge, listener = Judge(), Listener(download())
    start = time.time()
    x = listener([load(f).astype(np.float32) for f in files])
    print(f'{(time.time()-start)/len(files):.1f}s per phrase')
    study = judge.saved['sample_features']
    known = lambda part: judge.known(part, judge.saved['voice_mean'], judge.saved['voice_spread'])
    print('acted', [c[1] for c in CALLERS])
    for name, score in (('first', judge.stranger), ('known', known)):
        p, change = score(x), np.abs(score(x)-score(study)).max()
        print(name, [(ALL[q.argmax()], round(float(q.max()), 2)) for q in p], 'largest change from the study', round(float(change), 3))
        assert change < .1


if __name__ == '__main__':
    main()
