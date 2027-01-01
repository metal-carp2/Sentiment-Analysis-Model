"""One step of the demo in its own process, so that all its memory is freed at the end. Prints JSON on the last line.

python demo/steps.py download | words FILE | emotion FILE | reply TOPIC EMOTION
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from demo.agent import EARS, LLM, Agent, forget, transcribe


def download():
    from huggingface_hub import hf_hub_download, snapshot_download
    from demo.voice import download as voice
    voice()
    snapshot_download(**EARS)
    forget(hf_hub_download(**LLM))


def words(file):
    import soundfile as sf
    import soxr
    audio, rate = sf.read(file, dtype='float32', always_2d=True)
    return transcribe(soxr.resample(audio.mean(1), rate, 16000))


def emotion(file):
    """Scores for the clip on its own, and after 12 of the speaker's other clips."""
    import librosa
    import numpy as np
    from demo.voice import ALL, RATE, Judge, Listener, download as voice, phrases
    path = voice()
    x = Listener(path)(phrases(librosa.load(file, sr=RATE)[0])[1])
    forget(path)
    judge = Judge()
    alone, known = judge.stranger(x), judge(np.concatenate([judge.saved['example_features'], x]))[-len(x):]
    return [dict(zip(ALL, p.mean(0).tolist())) for p in (alone, known)]


def reply(topic, mood):
    """The reply with the emotion, and without it."""
    agent = Agent()
    return agent.reply(topic, mood), agent.reply(topic)


if __name__ == '__main__':
    print(json.dumps({'download': download, 'words': words, 'emotion': emotion, 'reply': reply}[sys.argv[1]](*sys.argv[2:])))
