"""End-to-end check with the real models: same features as the study, sensible replies, memory and speed."""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import librosa
import numpy as np
from demo.agent import Agent
from demo.voice import ALL, RATE, Judge, Listener, download
from research.corpora import load

CALLS = (('My package was supposed to be here three days ago and nobody is telling me anything!', 'angry'), ('It is order four five two one.', 'angry'),
         ('It was due on Monday.', 'neutral'), ('Okay, thank you.', 'calm')), (('Hi, I got charged twice for the same pair of shoes.', 'fear'), ('The first was on Friday and then again on Saturday.', 'sad')), (
         ('The blender you sent me came broken.', 'sad'), ('The glass is cracked.', 'sad')), (('Hello? I need some help.', 'angry'),), (('Hello? I need some help.', 'happy'),)


LIMIT = 2.2  # GB. Streamlit stops an app near 2.7 GB, and it counts memory that Linux could take back.


def memory(stage, limit=None):
    """Print what this process holds now and held at its worst, counting every kind of memory."""
    now = dict(line.split(':') for line in Path('/proc/self/status').read_text().splitlines() if line.startswith(('RssAnon', 'RssFile', 'VmRSS', 'VmHWM')))
    now = {k: int(v.split()[0])/1e6 for k, v in now.items()}
    group = Path('/sys/fs/cgroup'+Path('/proc/self/cgroup').read_text().strip().split('::')[-1])
    if (group/'memory.peak').exists():
        now |= {'all': int((group/'memory.current').read_text())/1e9, 'all_peak': int((group/'memory.peak').read_text())/1e9}
    print('memory', stage, {k: round(v, 2) for k, v in now.items()}, 'GB')
    assert limit is None or now['VmHWM'] < limit, f'over {limit} GB'


def main():
    files = sorted((ROOT/'samples').glob('*.wav'))  # neutral, happy, angry
    start = time.time()
    memory('at the start')
    listener, judge = Listener(download()), Judge()
    memory('with the voice model')
    agent = Agent()
    memory('with the agent')
    print(f'loaded in {time.time()-start:.0f}s')
    start = time.time()
    x = listener([load(f).astype(np.float32) for f in files])
    print(f'{(time.time()-start)/len(files):.1f}s per phrase')
    memory('after listening')
    study = judge.saved['sample_features']
    for name, score in (('stranger', judge.stranger), ('adapted', lambda part: judge(np.concatenate([judge.saved['example_features'], part]))[-3:])):
        p, change = score(x), np.abs(score(x)-score(study)).max()
        print(name, [(ALL[q.argmax()], round(float(q.max()), 2)) for q in p], 'largest change from the study', round(float(change), 3))
        assert change < .1
    start = time.time()
    print('words:', agent.transcribe(librosa.load(files[2], sr=RATE)[0]), f'{time.time()-start:.1f}s')
    for lines in CALLS:
        turns = []
        for words, emotion in lines:
            turns.append(('user', words))
            start = time.time()
            turns.append(('assistant', agent.reply(turns, emotion)))
            print(f'[{emotion}] {words}\n    {turns[-1][1]} ({time.time()-start:.1f}s)')
            assert turns[-1][1]
    memory('at the end', LIMIT)


if __name__ == '__main__':
    main()
