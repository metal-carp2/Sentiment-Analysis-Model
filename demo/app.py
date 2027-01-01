"""Streamlit demo: a real estate agent that answers a caller's tone as well as their words. Run: streamlit run demo/app.py"""
import base64
import json
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import altair as alt
import numpy as np
import pandas as pd
import soundfile as sf
import streamlit as st
from demo.agent import CALLERS
from demo.record import SAVED, step

CODE = 'https://github.com/metal-carp2/Sentiment-Analysis-Model/tree/feat/pytorch-baseline'


@st.cache_resource
def turn():
    """The models run for one visitor at a time."""
    return threading.Lock()


@st.cache_data(show_spinner=False)
def live(*args):
    with turn():
        return step(*args)


@st.cache_data
def saved():
    return json.loads((SAVED/'answers.json').read_text(encoding='utf-8'))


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


def walk(caller, now):
    """One call, step by step, from the saved answers or from the models running now."""
    name, truth, question, _ = CALLERS[caller]
    kept = saved()[caller]
    st.header(f'Caller {caller+1}')
    st.caption('The models are running on this server now.' if now else 'These answers were saved from an earlier run of the same models.')
    if now:
        with st.spinner('Downloading the models (2.2 GB, first time only)'):
            live('download')
    with st.container(border=True):
        st.subheader('Words')
        wave(ROOT/'samples/callers'/name)
        with st.spinner('Writing down the words'):
            words = live('words', caller) if now else kept['words']
        st.markdown(f'> {words}')
        st.caption('Written down by Whisper base.')
    with st.container(border=True):
        st.subheader('Emotion')
        with st.spinner('Listening to the voice'):
            first, known = live('emotion', caller) if now else (kept['first'], kept['known'])
        left, right = st.columns(2)
        for side, title, p, note in ((left, 'First hearing', first, '83% accurate in testing: 1,197 of 1,440 clips, each heard on its own.'),
                                     (right, 'Knows the speaker', known, '89% accurate in testing: 1,278 of 1,440 clips, using 60 unlabelled clips of each speaker.')):
            with side:
                best = top(p)
                mark = 'right' if best == truth else f'wrong, the actor was playing {truth}'
                st.metric(title, f'{best.capitalize()}, {p[best]:.0%}', mark, delta_color='off', delta_arrow='off')
                chart(p)
                st.caption(note)
    with st.container(border=True):
        st.subheader('Reply')
        st.caption('RAVDESS actors only read fixed sentences, so the question here is one we wrote.')
        st.chat_message('user').write(question)
        with st.spinner('Writing the reply'):
            reply, plain = live('reply', caller, top(known)) if now else (kept['reply'], kept['plain'])
        st.chat_message('assistant').write(reply)
        with st.spinner('Recording the reply'):
            sound = base64.b64decode(live('say', reply)) if now else (SAVED/f'{caller}.wav').read_bytes()
        st.audio(sound, format='audio/wav', autoplay=True)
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
    now = st.toggle('Run the models live', help='Takes a minute or more for each call on this small server.')
    for row in (range(0, 3), range(3, 6)):
        for column, caller in zip(st.columns(3), row):
            with column.container(border=True):
                st.markdown(f'**Caller {caller+1}**')
                st.audio(str(ROOT/'samples/callers'/CALLERS[caller][0]))
                if st.button('Answer', key=f'answer{caller}', width='stretch'):
                    st.session_state.caller = caller
    if 'caller' in st.session_state:
        walk(st.session_state.caller, now)


main()
