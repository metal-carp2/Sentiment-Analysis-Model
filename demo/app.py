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
BLUE = '#2272B4'
STYLE = """<style>
.stMainBlockContainer {max-width: 1240px; padding-top: 3.5rem}
.st-key-callers {gap: 0; padding: 0; overflow: hidden}
.st-key-callers [class*="st-key-row"] {margin: 0; padding: .6rem 1rem; border-top: 1px solid #DCE3E8}
.st-key-callers .st-key-row0 {border-top: 0}
.st-key-row%s {background: #E8F1F8; box-shadow: inset 3px 0 #2272B4}
.st-key-without, .st-key-with {background: #F3F5F7; border: 1px solid #DCE3E8; border-radius: 16px; padding: 0 1rem 1rem}
.st-key-with {background: #E8F1F8; border-color: #A9CBE3}
.st-key-without h3, .st-key-with h3 {width: fit-content; margin: 0 auto; padding: .3rem 1rem .4rem; background: #fff; border-radius: 0 0 10px 10px}
</style>"""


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
    """All eight scores, with the winner in blue."""
    data = pd.DataFrame({'emotion': list(p), 'score': list(p.values()), 'best': [name == top(p) for name in p]})
    bars = alt.Chart(data).mark_bar(cornerRadiusEnd=4, height=12).encode(
        x=alt.X('score', title=None, axis=alt.Axis(format='%', grid=False, tickCount=3), scale=alt.Scale(domain=[0, 1])),
        y=alt.Y('emotion', title=None, sort='-x', axis=alt.Axis(labelOverlap=False)),
        color=alt.Color('best', legend=None, scale=alt.Scale(domain=[True, False], range=[BLUE, '#AFBFCA'])),
        tooltip=['emotion', alt.Tooltip('score', format='.0%')])
    st.altair_chart(bars.properties(height=200), width='stretch')


def wave(file):
    """The clip over time."""
    audio, rate = sf.read(file, dtype='float32', always_2d=True)
    peaks = np.array([np.abs(part).max() for part in np.array_split(audio, 160)])
    data = pd.DataFrame({'time': np.linspace(0, len(audio)/rate, len(peaks)), 'top': peaks, 'bottom': -peaks})
    area = alt.Chart(data).mark_area(color=BLUE, interpolate='monotone').encode(
        x=alt.X('time', title='Seconds', axis=alt.Axis(grid=False, tickCount=4)), y=alt.Y('top', axis=None), y2='bottom')
    st.altair_chart(area.properties(height=90), width='stretch')


def pick(caller):
    st.session_state.caller = caller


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
        for side, title, p, note in zip(st.columns(2), ('First hearing', 'Knows the speaker'), (first, known),
                                        ('83% accurate in testing: 1,197 of 1,440 clips, each heard on its own.',
                                         '89% accurate in testing: 1,278 of 1,440 clips, using 60 unlabelled clips of each speaker.')):
            with side:
                best = top(p)
                mark = 'right' if best == truth else f'wrong, the actor was playing {truth}'
                st.metric(title, f'{best.capitalize()}, {p[best]:.0%}', mark, delta_color='off', delta_arrow='off')
                chart(p)
                st.caption(note)
    with st.container(border=True):
        st.subheader('Reply')
        st.chat_message('user', avatar=':material/person:').write(question)
        st.caption('RAVDESS actors only read fixed sentences, so this question is one we wrote.')
        with st.spinner('Writing the reply'):
            reply, plain = live('reply', caller, top(known)) if now else (kept['reply'], kept['plain'])
        left, right = st.columns(2)
        with left.container(key='without'):
            st.subheader('Without emotion', anchor=False)
            st.chat_message('assistant', avatar=':material/real_estate_agent:').write(plain)
        with right.container(key='with'):
            st.subheader('With emotion', anchor=False)
            st.chat_message('assistant', avatar=':material/real_estate_agent:').write(reply)
            with st.spinner('Recording the reply'):
                sound = base64.b64decode(live('say', reply)) if now else (SAVED/f'{caller}.wav').read_bytes()
            st.audio(sound, format='audio/wav', autoplay=True)


def main():
    st.set_page_config(page_title='Real estate calls', page_icon=':material/call:', layout='wide')
    st.html(STYLE % st.session_state.get('caller', 'none'))
    st.title('A real estate agent that listens to tone of voice')
    st.write('Six people are calling a real estate agency. Play a voice, guess how they feel, then let the model answer the call.')
    totals = json.loads((ROOT/'docs/live.json').read_text(encoding='utf-8'))['totals']
    for side, title, key, when in zip(st.columns(2), ('Accuracy once it knows the speaker', 'Accuracy on first hearing'), ('knowing_60_clips', 'first_hearing'),
                                      ('after 60 clips of each speaker', 'from a single clip')):
        with side.container(border=True, height='stretch'):
            st.metric(title, f"{totals[key]/totals['clips']:.0%}")
            st.caption(f"{totals[key]:,} of {totals['clips']:,} clips right {when}, choosing from eight emotions.")
    left, right = st.columns([2, 3], gap='medium')
    with left:
        st.header('Callers')
        with st.container(border=True, key='callers'):
            for caller, (name, *_) in enumerate(CALLERS):
                with st.container(horizontal=True, vertical_alignment='center', wrap=False, key=f'row{caller}'):
                    st.markdown(f'**Caller {caller+1}**', width='content')
                    st.audio(str(ROOT/'samples/callers'/name))
                    st.button('Answer', key=f'answer{caller}', on_click=pick, args=(caller,))
        now = st.toggle('Run the models live', help='Takes a minute or more for each call on this small server.')
    with right:
        if 'caller' in st.session_state:
            walk(st.session_state.caller, now)
        else:
            st.header('Call')
            with st.container(border=True):
                st.write('No call yet. Press **Answer** next to a caller to see what the model hears and how the agent replies.')
    st.caption('Tested on 24 RAVDESS actors, each scored by a model that never trained on them. These callers are six of those actors, '
               'drawn at random and left out of training. The agency is made up.')
    st.link_button('Code on GitHub', CODE, icon=':material/code:')


main()
