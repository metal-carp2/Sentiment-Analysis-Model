"""The support agent: speech to text, and a small language model that answers."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from demo.voice import RATE, forget

LLM = {'repo_id': 'Qwen/Qwen2.5-1.5B-Instruct-GGUF', 'filename': 'qwen2.5-1.5b-instruct-q4_k_m.gguf',
       'revision': '91cad51170dc346986eccefdc2dd33a9da36ead9'}
EARS = {'repo_id': 'Systran/faster-whisper-base.en', 'revision': '3d3d5dee26484f91867d81cb899cfcf72b96be6c'}

RULES = ('You are Sam, a phone agent for a real estate agency that rents and sells homes. You are on a live call and your words are read aloud. '
         'Reply with one short sentence that shows you understood, then ask one question that fits their problem. '
         'For a repair, ask for the address. For a deposit, ask for the date they moved out or the address. For a viewing, ask which day suits them. '
         'Never ask for something the caller already told you. Never claim you have checked, booked or fixed anything, because you cannot. '
         'Plain speech only.')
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


def fetch():
    """Download both models, once. Returns the paths of the language model and the speech to text model."""
    from huggingface_hub import hf_hub_download, snapshot_download
    llm, ears = hf_hub_download(**LLM), snapshot_download(**EARS)
    forget(llm)
    return llm, ears


class Ears:
    """Speech to text."""

    def __init__(self, path):
        from faster_whisper import WhisperModel
        self.model = WhisperModel(path, device='cpu', compute_type='int8', cpu_threads=2)

    def transcribe(self, audio):
        """Words in a 16 kHz recording."""
        parts, _ = self.model.transcribe(audio, beam_size=1, language='en', condition_on_previous_text=False)
        return ' '.join(p.text.strip() for p in parts)

    def close(self):
        self.model.model.unload_model()


class Agent:
    def __init__(self, path):
        from llama_cpp import Llama
        # llama.cpp makes a rearranged copy of the weights for speed. Mapping the file too would keep both in memory.
        self.llm = Llama(path, n_ctx=1024, n_threads=2, use_mmap=False, verbose=False)
        forget(path)

    def close(self):
        self.llm.close()

    def reply(self, turns, emotion, changed=True):
        """Answer the last turn. Turns are (who, words) with who either 'user' or 'assistant'.

        When the caller's mood has just changed, a fixed opening line acknowledges it.
        """
        chat = [{'role': 'system', 'content': f'{RULES} {TONE.get(emotion, "")}'.strip()}]
        chat += [{'role': who, 'content': words} for who, words in turns[-8:]]
        out = self.llm.create_chat_completion(chat, max_tokens=80, temperature=0, repeat_penalty=1.1)
        text = finish(out['choices'][0]['message']['content'])
        return greet(text, emotion) if changed else text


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
