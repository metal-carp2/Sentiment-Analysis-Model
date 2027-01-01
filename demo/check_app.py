"""Run the page with saved answers and with the real models, and measure memory."""
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from streamlit.testing.v1 import AppTest
from demo.agent import CALLERS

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
    # Every caller from the saved answers, then two with the models running.
    for caller, now in [(c, False) for c in range(len(CALLERS))]+[(1, True), (2, True)]:
        start = time.time()
        page.toggle[0].set_value(now)
        page.button(key=f'answer{caller}').click().run()
        assert not page.exception, page.exception
        print(f'Caller {caller+1}, {"live" if now else "saved"}:', [(m.value, m.delta) for m in page.metric], 'without:', page.chat_message[1].markdown[0].value, '| with:', page.chat_message[2].markdown[0].value, f'({time.time()-start:.1f}s)')
    print('highest memory in GB', {k: round(v, 2) for k, v in peak.items()})
    assert {'words', 'emotion', 'reply', 'say'} <= set(peak) and max(peak.values()) < LIMIT


if __name__ == '__main__':
    main()
