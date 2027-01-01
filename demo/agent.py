"""The support agent: speech to text, and a small language model that answers."""
import os
import re

LLM = {'repo_id': 'Qwen/Qwen2.5-1.5B-Instruct-GGUF', 'filename': 'qwen2.5-1.5b-instruct-q4_k_m.gguf',
       'revision': '91cad51170dc346986eccefdc2dd33a9da36ead9'}
EARS = {'repo_id': 'Systran/faster-whisper-base.en', 'revision': '3d3d5dee26484f91867d81cb899cfcf72b96be6c'}

RULES = ('You are Sam, a phone agent for a real estate agency that rents and sells homes. You are on a live call and your words are read aloud. '
         'Reply with one short sentence that shows you understood the problem, then ask one question. '
         'Never claim you have checked, booked or fixed anything, because you cannot. Plain speech only.')
# What the caller says, and what the agent should find out.
QUESTIONS = {'A repair': ('The heating in my apartment has been broken for two weeks and nobody has come to fix it.', 'Ask for the address of the apartment.'),
             'A deposit': ('I moved out a month ago and I still have not got my deposit back.', 'Ask for the address of the apartment they moved out of.'),
             'A viewing': ('I have asked twice to see the two-bedroom house on Oak Street. Can I come this week?', 'Ask which day this week suits them.')}
TONE = {'angry': 'The caller sounds angry. Apologise once, stay calm, and get to the fix.',
        'disgust': 'The caller sounds fed up. Apologise once and get to the fix.',
        'fear': 'The caller sounds worried. Reassure them first.',
        'sad': 'The caller sounds upset. Be gentle and kind first.',
        'surprise': 'The caller sounds surprised. Explain things clearly.',
        'happy': 'The caller sounds happy. Be warm and upbeat.',
        'calm': 'The caller sounds calm. Be friendly and efficient.',
        'neutral': 'The caller sounds neutral. Be friendly and efficient.'}


OPENERS = {'angry': "I'm really sorry about this, and I want to get it sorted.", 'disgust': "I'm sorry, that's not good enough.",
           'fear': "I understand the worry, and we'll work through it together.", 'sad': "I'm so sorry, that must be disappointing.",
           'surprise': "I can see that was unexpected."}


def forget(path):
    """Ask Linux to drop its cached copy of a file, which can count towards a memory limit."""
    if hasattr(os, 'posix_fadvise'):
        with open(path, 'rb') as file:
            os.fsync(file.fileno())
            os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def transcribe(audio):
    """Words in a 16 kHz recording."""
    from faster_whisper import WhisperModel
    from huggingface_hub import snapshot_download
    parts, _ = WhisperModel(snapshot_download(**EARS), device='cpu', compute_type='int8', cpu_threads=2).transcribe(
        audio, beam_size=1, language='en', condition_on_previous_text=False)
    return ' '.join(p.text.strip() for p in parts)


class Agent:
    def __init__(self):
        from huggingface_hub import hf_hub_download
        from llama_cpp import Llama
        path = hf_hub_download(**LLM)
        # llama.cpp makes a rearranged copy of the weights for speed. Mapping the file too would keep both in memory.
        self.llm = Llama(path, n_ctx=1024, n_threads=2, use_mmap=False, verbose=False)
        forget(path)

    def reply(self, topic, emotion=''):
        """Answer one of QUESTIONS. For some moods a fixed opening line comes first."""
        question, ask = QUESTIONS[topic]
        chat = [{'role': 'system', 'content': ' '.join(filter(None, (RULES, ask, TONE.get(emotion))))}, {'role': 'user', 'content': question}]
        out = self.llm.create_chat_completion(chat, max_tokens=80, temperature=0, repeat_penalty=1.1)
        return greet(finish(out['choices'][0]['message']['content']), emotion)


def greet(text, emotion):
    """Put the opening line first, in place of the model's own stock apology."""
    if emotion not in OPENERS:
        return text
    rest = re.sub(r"^((I'm|I am) (so |very |really )?sorry|I apologi[sz]e|I understand|Hello|Hi)\b[^.!?]*[.!]\s*", '', text)
    return f'{OPENERS[emotion]} {rest or text}'


def finish(text):
    """Spoken text on one line, ending at the first question or a whole sentence."""
    text = ' '.join(re.sub(r'[*#_`]', '', text).split())
    if '?' in text:
        return text[:text.index('?')+1]
    end = max(text.rfind('.'), text.rfind('!'))
    return text[:end+1] if end > 0 else text
