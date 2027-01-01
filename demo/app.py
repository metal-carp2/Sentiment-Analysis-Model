"""Streamlit demo: a customer service call where the agent hears how you sound. Run: streamlit run demo/app.py"""
import hashlib
import io
import json
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import altair as alt
import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import streamlit as st
from demo.agent import Agent
from demo.voice import ALL, RATE, Judge, Listener, download, phrases

LONGEST, MOST = 30, 6  # seconds and phrases read per turn, to keep replies quick on a small server
CLIPS = {'Angry': ('03-01-05-01-01-01-01.wav', 'angry'), 'Happy': ('03-01-03-01-01-01-01.wav', 'happy'), 'Neutral': ('03-01-01-01-01-01-01.wav', 'neutral')}
WARMUP = (('angry', 'I have been waiting for three weeks!'), ('happy', 'That is great, thank you so much!'),
          ('sad', 'It was a gift, and it arrived broken.'), ('calm', 'There is no rush, take your time.'),
          ('fear', 'Someone used my card, what do I do?'), ('surprise', 'Wait, you charged me twice?'),
          ('disgust', 'This smells awful, I want it gone.'), ('neutral', 'My order number is four five two one.'),
          ('angry', 'Nobody ever calls me back!'), ('happy', 'Perfect, that fixed it!'),
          ('sad', 'I was really looking forward to it.'), ('calm', 'Thanks, I can wait for the new one.'))


@st.cache_resource(show_spinner=False)
def models():
    bar = st.progress(0., 'Getting the voice model (841 MB, first visit only)')
    path = download(lambda share: bar.progress(share, 'Getting the voice model (841 MB, first visit only)'))
    bar.progress(1., 'Loading the voice model and the agent')
    found = Listener(path), Judge(), Agent(), threading.Lock()
    bar.empty()
    return found


def read(source, longest=LONGEST):
    audio, rate = sf.read(source, dtype='float32', always_2d=True)
    audio = audio.mean(1)
    return (audio if rate == RATE else librosa.resample(audio, orig_sr=rate, target_sr=RATE))[:longest*RATE]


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
    data = pd.DataFrame({'emotion': ALL, 'score': p})
    bars = alt.Chart(data).mark_bar(color='#257de0', cornerRadiusEnd=4, height=14).encode(
        x=alt.X('score', title=None, axis=alt.Axis(format='%', grid=False, tickCount=3), scale=alt.Scale(domain=[0, 1])),
        y=alt.Y('emotion', title=None, sort='-x', axis=alt.Axis(labelOverlap=False)), tooltip=['emotion', alt.Tooltip('score', format='.0%')])
    st.altair_chart(bars.properties(height=210), width='stretch')


def hear(audio, longest=MOST):
    """Voice features for each phrase, with a progress bar."""
    listener, _, _, lock = models()
    clips = phrases(audio)[1][:longest]
    if not clips:
        return None
    bar = st.progress(0., 'Listening to the tone')
    with lock:
        x = listener(clips, lambda share: bar.progress(min(share, 1.), 'Listening to the tone'))
    bar.empty()
    return x


def answer(turns, emotion, changed):
    with st.spinner('The agent is thinking'):
        _, _, agent, lock = models()
        with lock:
            return agent.reply(turns, emotion, changed)


def example():
    st.header('1. Watch an example')
    st.write('This is an actor from RAVDESS, a research set of acted speech. The demo model never trained on this person. '
             'RAVDESS actors all say fixed sentences, so here the agent reacts to the tone, not the words.')
    choice = st.segmented_control('Caller', list(CLIPS), default='Angry', label_visibility='collapsed') or 'Angry'
    file, truth = CLIPS[choice]
    st.audio(str(ROOT/'samples'/file))
    if st.button('Run the example', type='primary'):
        x = hear(read(ROOT/'samples'/file))
        _, judge, _, _ = models()
        before = judge.stranger(x).mean(0)
        after = judge(np.concatenate([judge.saved['example_features'], x]))[-len(x):].mean(0)
        reply = answer([('user', 'Hello? I need some help.')], ALL[after.argmax()], True)
        st.session_state.example = choice, before, after, reply, str(time.time())
    done = st.session_state.get('example')
    if done and done[0] == choice:
        _, before, after, reply, key = done
        left, right = st.columns(2)
        for side, title, p in ((left, 'First time hearing them', before), (right, 'After 12 of their other clips', after)):
            with side:
                mark = 'correct' if ALL[p.argmax()] == truth else f'the actor was {truth}'
                st.metric(title, f'{ALL[p.argmax()].capitalize()}, {p.max():.0%}', mark, delta_color='off', delta_arrow='off')
                chart(p)
        st.caption(f'The agent was told that the caller needs help and sounds {ALL[after.argmax()]}. It answers:')
        st.chat_message('assistant').write(reply)
        speak(reply, key)


def learn(x):
    """Add phrases to what the model knows of this caller, and score them in that light."""
    state = st.session_state
    state.voice = x if state.voice is None else np.concatenate([state.voice, x])
    return models()[1](state.voice)[-len(x):].mean(0)


def warmup():
    with st.expander('Optional: give it a head start on your voice'):
        st.write('The model adapts to you as you talk. To speed that up, read these lines in one recording and act out each mood. '
                 'Pause for a second between lines.')
        st.table(pd.DataFrame(WARMUP, columns=['Mood', 'Line']))
        clip = st.audio_input('Record the twelve lines', key=f"warm{st.session_state.round}")
        if clip and (name := hashlib.sha256(clip.getvalue()).hexdigest()) != st.session_state.get('warm_done'):
            x = hear(read(io.BytesIO(clip.getvalue()), longest=90), longest=len(WARMUP))
            st.session_state.warm_done = name
            if x is None:
                st.warning('I could not hear any speech. Check the microphone and try again.')
            else:
                learn(x)
                st.success(f'Heard {len(x)} lines.')


def call():
    state = st.session_state
    st.header('2. Now you call')
    st.write('You are a customer of an online store, and you speak first. Try: a parcel that never came, a double charge, or something that arrived broken.')
    warmup()
    heard = 0 if state.voice is None else len(state.voice)
    st.caption(f'Adapting to your voice: {heard} phrase{"" if heard == 1 else "s"} heard so far.' if heard else 'The model has not heard you yet. It adapts to your voice from your first sentence.')
    for i, turn in enumerate(state.turns):
        with st.chat_message(turn['who']):
            st.write(turn['words'])
            if 'p' in turn:
                with st.popover(f"Sounded {ALL[turn['p'].argmax()]} ({turn['p'].max():.0%})"):
                    chart(turn['p'])
                    st.caption(f"Without adapting to you: {ALL[turn['alone'].argmax()]} ({turn['alone'].max():.0%}).")
            elif i == len(state.turns)-1:
                speak(turn['words'], turn['key'])
    clip = st.audio_input('Speak to the agent', key=f"call{state.round}-{len(state.turns)}")
    if clip:
        audio, start = read(io.BytesIO(clip.getvalue())), time.time()
        x = hear(audio)
        _, judge, agent, lock = models()
        with lock:
            words = agent.transcribe(audio) if x is not None else ''
        if not words:
            st.warning('I could not hear any speech. Check the microphone and try again.')
            return
        p, before = learn(x), [t['p'].argmax() for t in state.turns if 'p' in t]
        turns = [(t['who'], t['words']) for t in state.turns]+[('user', words)]
        reply = answer(turns, ALL[p.argmax()], not before or before[-1] != p.argmax())
        state.turns += [{'who': 'user', 'words': words, 'p': p, 'alone': judge.stranger(x).mean(0)},
                        {'who': 'assistant', 'words': reply, 'key': str(time.time())}]
        state.took = time.time()-start
        st.rerun()
    if state.turns:
        st.caption(f'The last reply took {state.took:.1f} seconds.')
    if state.turns or heard:
        if st.button('Hang up and start over'):
            state.turns, state.voice, state.round = [], None, state.round+1
            st.rerun()


def main():
    st.set_page_config(page_title='Emotion-aware support call', page_icon=':material/call:')
    for name, value in (('turns', []), ('voice', None), ('round', 0)):
        st.session_state.setdefault(name, value)
    st.title('A support agent that hears how you sound')
    scores = json.loads((ROOT/'docs/live.json').read_text(encoding='utf-8'))
    st.caption(f"Research demo. On acted speech from people it never heard, the voice model names the right emotion out of eight "
               f"{scores['calls']['mixed']['stranger']['all']:.0%} of the time, or {scores['calls']['mixed']['adapted']['all']:.0%} when it adapts during the call. Real callers are harder. "
               'Your recordings go to the server running this page and are not saved. The store and the agent are not real.')
    models()
    example()
    st.divider()
    call()


main()
