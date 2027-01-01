"""Streamlit demo: a real estate agent that answers a caller's tone as well as their words. Run: streamlit run demo/app.py"""
import json
import subprocess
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
from demo.agent import QUESTIONS

CLIPS = {'Angry': ('03-01-05-01-01-01-01.wav', 'angry'), 'Happy': ('03-01-03-01-01-01-01.wav', 'happy'), 'Neutral': ('03-01-01-01-01-01-01.wav', 'neutral')}


@st.cache_resource
def turn():
    """One step runs at a time, even with several visitors."""
    return threading.Lock()


def step(*args):
    """Run demo/steps.py and return its answer. A separate process gives all its memory back."""
    with turn():
        done = subprocess.run([sys.executable, '-W', 'ignore', str(ROOT/'demo/steps.py'), *args], capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f'The {args[0]} step failed: {done.stderr[-1500:]}')
    return json.loads(done.stdout.splitlines()[-1])


@st.cache_resource(show_spinner='Getting the models, about 2.1 GB. This takes a minute or two, on the first visit only.')
def download():
    step('download')


saved = st.cache_data(show_spinner=False)(step)


def speak(words, key):
    """Read the words aloud with the browser's own voice, once per reply."""
    st.html(f"""<script>(() => {{
        const key = {json.dumps('said-'+key)};
        if (!window.speechSynthesis || window[key]) return;
        window[key] = true;
        speechSynthesis.cancel();
        const line = new SpeechSynthesisUtterance({json.dumps(words).replace('<', chr(92)+'u003c')});
        line.lang = 'en-US';
        speechSynthesis.speak(line);
    }})()</script>""", unsafe_allow_javascript=True)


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


def walk(caller, topic, key):
    """One call, step by step."""
    name, truth = CLIPS[caller]
    file = str(ROOT/'samples'/name)
    with st.container(border=True):
        st.subheader('1. The caller speaks')
        st.audio(file)
        wave(file)
    with st.container(border=True):
        st.subheader('2. Speech becomes text')
        with st.spinner('Whisper base is writing down the words'):
            words = saved('words', file)
        st.markdown(f'> {words}')
        st.caption('The same words are said in every mood, so the text alone cannot tell you how the caller feels.')
    with st.container(border=True):
        st.subheader('3. The voice gives the emotion')
        with st.spinner('Whisper large-v3 is listening to the tone'):
            before, after = saved('emotion', file)
        left, right = st.columns(2)
        for side, title, p in ((left, 'First time hearing them', before), (right, 'After 12 of their other clips', after)):
            with side:
                best = max(p, key=p.get)
                mark = 'correct' if best == truth else f'the actor was {truth}'
                st.metric(title, f'{best.capitalize()}, {p[best]:.0%}', mark, delta_color='off', delta_arrow='off')
                chart(p)
    mood = max(after, key=after.get)
    with st.container(border=True):
        st.subheader('4. The language model answers')
        st.write(f'RAVDESS actors do not talk about homes, so this step uses a sample question and the emotion from step 3, **{mood}**.')
        st.chat_message('user').write(QUESTIONS[topic][0])
        with st.spinner('Qwen2.5 is writing the reply'):
            reply, plain = saved('reply', topic, mood)
        st.chat_message('assistant').write(reply)
        speak(reply, key)
        st.caption(f'Without the emotion it says: {plain}')


def main():
    st.set_page_config(page_title='Emotion-aware support call', page_icon=':material/call:')
    st.title('A real estate agent that hears how you sound')
    scores = json.loads((ROOT/'docs/live.json').read_text(encoding='utf-8'))['calls']['mixed']
    st.caption(f"Research demo. On acted speech from people it never heard, the voice model names the right emotion out of eight "
               f"{scores['stranger']['all']:.0%} of the time, or {scores['adapted']['all']:.0%} as it gets used to the speaker. Real callers are harder. "
               'The caller is an actor from RAVDESS, a research set of acted speech, and the demo model never trained on them. The agency is not real.')
    download()
    caller = st.segmented_control('How the caller sounds', list(CLIPS), default='Angry') or 'Angry'
    topic = st.segmented_control('What they ask about', list(QUESTIONS), default='A repair') or 'A repair'
    if st.button('Run the call', type='primary'):
        st.session_state.run = caller, topic, str(time.time())
    run = st.session_state.get('run')
    if run and run[:2] == (caller, topic):
        walk(*run)


main()
