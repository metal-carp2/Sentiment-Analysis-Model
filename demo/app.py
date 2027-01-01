"""Streamlit demo: a real estate agent that answers a caller's tone as well as their words. Run: streamlit run demo/app.py"""
import base64
import subprocess
import json
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import altair as alt
import numpy as np
import pandas as pd
import soundfile as sf
import streamlit as st
from demo.agent import CALLERS

CODE = 'https://github.com/metal-carp2/Sentiment-Analysis-Model/tree/feat/pytorch-baseline'


class Desk:
    """Runs demo/steps.py, one step at a time for all visitors, and keeps the answers.

    Each step is a separate process, so its memory is free again when it ends.
    """

    def __init__(self):
        self.answers, self.lock = {}, threading.Lock()
        self('download')
        threading.Thread(target=self.prepare, daemon=True).start()

    def __call__(self, *args):
        args = tuple(map(str, args))
        with self.lock:
            if args not in self.answers:
                done = subprocess.run([sys.executable, '-W', 'ignore', str(ROOT/'demo/steps.py'), *args], capture_output=True, text=True)
                if done.returncode:
                    raise RuntimeError(f'The {args[0]} step failed: {done.stderr[-1500:]}')
                self.answers[args] = json.loads(done.stdout.splitlines()[-1])
            return self.answers[args]

    def prepare(self):
        """Work through every call in the background, so visitors wait less."""
        for caller in range(len(CALLERS)):
            self('words', caller)
            time.sleep(.5)  # let a waiting visitor go first
            mood = top(self('emotion', caller)[1])
            time.sleep(.5)
            text = self('reply', caller, mood)[0]
            time.sleep(.5)
            self('say', text)
            time.sleep(.5)


@st.cache_resource(show_spinner='Downloading the models (2.2 GB). This happens once and takes a minute or two.')
def desk():
    return Desk()


def top(p):
    return max(p, key=p.get)


def chart(p):
    data = pd.DataFrame({'emotion': list(p), 'score': list(p.values())})
    bars = alt.Chart(data).mark_bar(color='#257de0', cornerRadiusEnd=4, height=14).encode(
        x=alt.X('score', title=None, axis=alt.Axis(format='%', grid=False, tickCount=3), scale=alt.Scale(domain=[0, 1])),
        y=alt.Y('emotion', title=None, sort='-x', axis=alt.Axis(labelOverlap=False)), tooltip=['emotion', alt.Tooltip('score', format='.0%')])
    st.altair_chart(bars.properties(height=210), width='stretch')


def wave(file):
    """The clip over time."""
    audio, rate = sf.read(file, dtype='float32', always_2d=True)
    peaks = np.array([np.abs(part).max() for part in np.array_split(audio, 160)])
    data = pd.DataFrame({'time': np.linspace(0, len(audio)/rate, len(peaks)), 'top': peaks, 'bottom': -peaks})
    area = alt.Chart(data).mark_area(color='#257de0', interpolate='monotone').encode(
        x=alt.X('time', title='Seconds', axis=alt.Axis(grid=False, tickCount=4)), y=alt.Y('top', axis=None), y2='bottom')
    st.altair_chart(area.properties(height=110), width='stretch')


def walk(caller):
    """One call, step by step."""
    name, truth, question, _ = CALLERS[caller]
    st.header(f'Caller {caller+1}')
    with st.container(border=True):
        st.subheader('Words')
        wave(ROOT/'samples/callers'/name)
        with st.spinner('Writing down the words'):
            words = desk()('words', caller)
        st.markdown(f'> {words}')
        st.caption('Written down by Whisper base.')
    with st.container(border=True):
        st.subheader('Emotion')
        with st.spinner('Listening to the voice. This takes about 20 seconds the first time.'):
            before, after = desk()('emotion', caller)
        left, right = st.columns(2)
        for side, title, p, note in ((left, 'First hearing', before, '83% accurate in testing: 1,197 of 1,440 clips, each heard on its own.'),
                                     (right, 'Knows the speaker', after, '89% accurate in testing: 1,278 of 1,440 clips, using 60 unlabelled clips of each speaker.')):
            with side:
                best = top(p)
                mark = 'right' if best == truth else f'wrong, the actor was playing {truth}'
                st.metric(title, f'{best.capitalize()}, {p[best]:.0%}', mark, delta_color='off', delta_arrow='off')
                chart(p)
                st.caption(note)
    mood = top(after)
    with st.container(border=True):
        st.subheader('Reply')
        st.caption('RAVDESS actors only read fixed sentences, so the question here is one we wrote.')
        st.chat_message('user').write(question)
        with st.spinner('Writing the reply'):
            reply, plain = desk()('reply', caller, mood)
        st.chat_message('assistant').write(reply)
        with st.spinner('Recording the reply'):
            sound = desk()('say', reply)
        st.audio(base64.b64decode(sound), format='audio/wav', autoplay=True)
        st.caption(f'Without the emotion, the agent says: {plain}')


def main():
    st.set_page_config(page_title='Real estate calls', page_icon=':material/call:')
    st.title('A real estate agent that listens to tone of voice')
    st.write('Six people are calling a real estate agency. Play a voice, guess how they feel, then let the model answer the call.')
    totals = json.loads((ROOT/'docs/live.json').read_text(encoding='utf-8'))['totals']
    known, first = st.columns(2)
    for side, title, key, when in ((known, 'Accuracy once it knows the speaker', 'knowing_60_clips', 'after 60 clips of each speaker'),
                                   (first, 'Accuracy on first hearing', 'first_hearing', 'from a single clip')):
        side.metric(title, f"{totals[key]/totals['clips']:.0%}", border=True)
        side.caption(f"{totals[key]:,} of {totals['clips']:,} clips right {when}, choosing from eight emotions.")
    st.caption('Tested on 24 RAVDESS actors, each scored by a model that never trained on them. The callers below are six of those actors, '
               'drawn at random and left out of training. The agency is made up.')
    st.link_button('Code on GitHub', CODE, icon=':material/code:')
    desk()
    for row in (range(0, 3), range(3, 6)):
        for column, caller in zip(st.columns(3), row):
            with column.container(border=True):
                st.markdown(f'**Caller {caller+1}**')
                st.audio(str(ROOT/'samples/callers'/CALLERS[caller][0]))
                if st.button('Answer', key=f'answer{caller}', width='stretch'):
                    st.session_state.caller = caller
    if 'caller' in st.session_state:
        walk(st.session_state.caller)


main()
