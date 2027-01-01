"""Run the page with the real models, every caller with every question, and measure memory."""
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from streamlit.testing.v1 import AppTest
from demo.agent import QUESTIONS

LIMIT = 2.  # GB. Streamlit stops an app near 2.7 GB.
peak = {}


def watch():
    """Keep the highest memory of this process and its steps together, by step."""
    while True:
        total, step = 0, 'page only'
        for folder in Path('/proc').glob('[0-9]*'):
            try:
                command = (folder/'cmdline').read_text().split('\0')
                if any(part.endswith(('check_app.py', 'steps.py')) for part in command) and 'python' in command[0]:
                    total += int((folder/'status').read_text().split('VmRSS:')[1].split()[0])/1e6
                    if any(part.endswith('steps.py') for part in command):
                        step = command[command.index(str(ROOT/'demo/steps.py'))+1]
            except (OSError, IndexError):
                continue  # the process has just ended
        peak[step] = max(peak.get(step, 0), total)
        time.sleep(.05)


def main():
    threading.Thread(target=watch, daemon=True).start()
    page = AppTest.from_file(str(ROOT/'demo/app.py'), default_timeout=600).run()
    assert not page.exception, page.exception
    for topic in QUESTIONS:
        for caller in ('Angry', 'Happy', 'Neutral'):
            page.segmented_control[0].set_value(caller)
            page.segmented_control[1].set_value(topic).run()
            start = time.time()
            page.button[0].click().run()
            assert not page.exception, page.exception
            assert len(page.metric) == 2 and all(m.value.startswith(caller) for m in page.metric)
            print(f'{caller}, {topic}: {page.chat_message[1].markdown[0].value} | {page.caption[-1].value} ({time.time()-start:.1f}s)')
    print('highest memory in GB', {k: round(v, 2) for k, v in peak.items()})
    assert {'words', 'emotion', 'reply'} <= set(peak) and max(peak.values()) < LIMIT


if __name__ == '__main__':
    main()
