"""Run the page itself with the real models: the example, then one call with a recorded clip."""
import resource
import sys
import time
from pathlib import Path
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def main():
    page = AppTest.from_file(str(ROOT/'demo/app.py'), default_timeout=600).run()
    assert not page.exception, page.exception
    for mood in ('Angry', 'Happy', 'Neutral'):
        page.segmented_control[0].set_value(mood).run()
        start = time.time()
        page.button[0].click().run()
        assert not page.exception, page.exception
        print(mood, [(m.label, m.value, m.delta) for m in page.metric], page.chat_message[0].markdown[0].value, f'{time.time()-start:.1f}s')
        assert all(m.value == mood for m in page.metric)
    print('peak memory', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6, 2), 'GB')


if __name__ == '__main__':
    sys.exit(main())
