"""Run the models on all six callers and save the answers in demo/saved, which the page shows by default."""
import base64
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from demo.agent import CALLERS

SAVED = ROOT/'demo/saved'


def step(*args):
    """Run one step of demo/steps.py in its own process, so its memory is free again when it ends."""
    done = subprocess.run([sys.executable, '-W', 'ignore', str(ROOT/'demo/steps.py'), *map(str, args)], capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f'The {args[0]} step failed: {done.stderr[-1500:]}')
    return json.loads(done.stdout.splitlines()[-1])


def main():
    SAVED.mkdir(exist_ok=True)
    answers = []
    for caller in range(len(CALLERS)):
        words, (first, known) = step('words', caller), step('emotion', caller)
        reply, plain = step('reply', caller, max(known, key=known.get))
        (SAVED/f'{caller}.wav').write_bytes(base64.b64decode(step('say', reply)))
        answers.append({'words': words, 'first': first, 'known': known, 'reply': reply, 'plain': plain})
        print(caller+1, max(known, key=known.get), reply)
    (SAVED/'answers.json').write_text(json.dumps(answers, indent=1)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
