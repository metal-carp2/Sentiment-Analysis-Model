"""Run the page with the real models: every caller with every question."""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from streamlit.testing.v1 import AppTest
from demo.check import LIMIT, memory


def main():
    page = AppTest.from_file(str(ROOT/'demo/app.py'), default_timeout=600).run()
    assert not page.exception, page.exception
    for topic in ('A repair', 'A deposit', 'A viewing'):
        for caller in ('Angry', 'Happy', 'Neutral'):
            page.segmented_control[0].set_value(caller)
            page.segmented_control[1].set_value(topic).run()
            start = time.time()
            page.button[0].click().run()
            assert not page.exception, page.exception
            assert len(page.metric) == 2 and all(m.value.startswith(caller) for m in page.metric)
            print(f'{caller}, {topic}: {page.chat_message[1].markdown[0].value} | {page.caption[-1].value} ({time.time()-start:.1f}s)')
    memory('at the end', LIMIT)


if __name__ == '__main__':
    main()
