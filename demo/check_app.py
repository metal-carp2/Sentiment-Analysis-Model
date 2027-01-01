"""Run the page with the real models: the example, a voice warm-up and a two-turn call, with clips in place of a microphone."""
import io
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import soundfile as sf
import streamlit as st
from streamlit.testing.v1 import AppTest
from demo.check import LIMIT, memory


def recording(files):
    """The clips one after another with a second of quiet between them, as WAV bytes."""
    parts = []
    for file in files:
        audio, rate = sf.read(file, dtype='float32')
        parts += [audio, np.zeros(rate, np.float32)]
    out = io.BytesIO()
    sf.write(out, np.concatenate(parts), rate, format='WAV')
    return io.BytesIO(out.getvalue())


def main():
    files = sorted((ROOT/'samples').glob('*.wav'))
    given = {}
    st.audio_input = lambda label, key=None, **_: given.get(key)
    page = AppTest.from_file(str(ROOT/'demo/app.py'), default_timeout=600).run()
    assert not page.exception, page.exception
    for mood in ('Angry', 'Happy', 'Neutral'):
        page.segmented_control[0].set_value(mood).run()
        start = time.time()
        page.button[0].click().run()
        assert not page.exception, page.exception
        print(mood, [(m.label, m.value) for m in page.metric], page.chat_message[0].markdown[0].value, f'{time.time()-start:.1f}s')
        assert all(m.value.startswith(mood) for m in page.metric) and len(page.metric) == 2
    for name, clips in (('warm0', files*4), ('call0-0', files[2:]), ('call0-2', files[1:2])):
        given[name] = recording(clips)
        start = time.time()
        page.run()
        assert not page.exception, page.exception
        print(name, [m.markdown[0].value for m in page.chat_message[1:]], [s.value for s in page.success], f'{time.time()-start:.1f}s')
    turns = page.session_state['turns']
    assert [t['who'] for t in turns] == ['user', 'assistant']*2
    assert len(page.session_state['voice']) >= 14
    print('heard', [(t['words'], float(t['p'].max())) for t in turns if 'p' in t])
    page.button[1].click().run()
    assert not page.exception and not page.session_state['turns'] and page.session_state['voice'] is None
    memory('at the end', LIMIT)


if __name__ == '__main__':
    main()
