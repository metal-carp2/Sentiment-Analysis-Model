"""One step of the demo in its own process, so that all its memory is freed at the end. Prints JSON on the last line.

python demo/steps.py download | words CALLER | emotion CALLER | reply CALLER EMOTION | say TEXT
"""
import base64
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from demo.agent import CALLERS, EARS, LLM, Agent, forget, speak, transcribe

CLIPS = ROOT/'samples/callers'


def download():
    from huggingface_hub import hf_hub_download, snapshot_download
    from demo.voice import download as voice
    voice()
    snapshot_download(**EARS)
    speak('Hello.')
    forget(hf_hub_download(**LLM))


def words(caller):
    import soundfile as sf
    import soxr
    audio, rate = sf.read(CLIPS/CALLERS[int(caller)][0], dtype='float32', always_2d=True)
    return transcribe(soxr.resample(audio.mean(1), rate, 16000))


def emotion(caller):
    """Scores for the clip on its own, and knowing the speaker from 60 clips."""
    import numpy as np
    from demo.voice import ALL, Judge, Listener, download as voice
    from research.corpora import load
    path = voice()
    x = Listener(path)([load(CLIPS/CALLERS[int(caller)][0]).astype(np.float32)])
    forget(path)
    judge = Judge()
    known = judge.known(x, judge.saved['voice_mean'][int(caller)], judge.saved['voice_spread'][int(caller)])
    return [dict(zip(ALL, p[0].tolist())) for p in (judge.stranger(x), known)]


def reply(caller, mood):
    """The reply with the emotion, and without it."""
    agent = Agent()
    return agent.reply(int(caller), mood), agent.reply(int(caller))


def say(text):
    return base64.b64encode(speak(text)).decode()


if __name__ == '__main__':
    steps = {'download': download, 'words': words, 'emotion': emotion, 'reply': reply, 'say': say}
    print(json.dumps(steps[sys.argv[1]](*sys.argv[2:])))
