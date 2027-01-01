# Speech Emotion Recognition

This project began as a tool for spotting customer emotion on service calls. It is now research on a question that comes up when any emotion model leaves the lab: can you trust its confidence on voices and recordings it has never heard?

Emotion models can skip clips they are unsure about. A developer picks a confidence cut-off on familiar data, say one that gives 80% accuracy, and ships it. I measured what that cut-off delivers on a speech corpus the model has never heard, and tested three ways to repair it. The code is PyTorch.

The best model here names one of eight emotions with **89.6% accuracy** on RAVDESS: 1,290 of 1,440 clips, from 24 actors it never trained on, after rescaling each actor's features with 60 unlabelled clips of that actor. Without those clips it scores 82.6%.

![Accuracy promised against accuracy delivered on six unseen corpora](docs/figures/promises.png)

Each panel leaves one corpus out of training. Points below the dashed line are broken promises.

## Findings

Cut-offs break on new corpora. With two training corpora, a cut-off set for 80% accuracy delivered 54% on RAVDESS, 52% on TESS and 30% on CREMA-D. Training on five corpora and rescaling each corpus with its own unlabelled clips brings those to 71%, 84% and 58%.

Two repairs failed. Choosing the cut-off from cross-corpus predictions mostly made the model stop answering. Adapting to the new corpus with the model's own guesses helped TESS and cost 7 points of recall on CREMA-D.

The third, corpus voting, is a trade. Over six corpora it keeps 73% of promises, up from 56%, and answers 60% of clips, down from 76%.

![Promises kept, clips answered and kept coverage for three methods](docs/figures/tradeoff.png)

I wrote down a pass rule for voting before scoring it on three new corpora. It had to beat both other cut-offs on two of them and did so on one, so by that rule it did not pass. The plan, the rules and every outcome are in [docs/protocol.md](docs/protocol.md).

## What this adds

1. A measurement of that failure on six corpora in three languages: 13,061 clips from 143 speakers.
2. Two measures. The promise gap is the average shortfall between promised and delivered accuracy. Kept coverage is the share of clips answered, counting only promises that were kept, so a model cannot score well by staying silent.
3. Corpus voting. One small model per training corpus votes on each clip. None has heard the new corpus, so their agreement is evidence that the answer carries over. A second model learns from held-out training corpora how much agreement to ask for.

Calibrating on held-out domains is an existing idea from machine learning. The application to speech emotion and the voting signal are what this project adds, as far as my search could tell. [docs/related_work.md](docs/related_work.md) lists the closest work.

## Accuracy on RAVDESS

Eight emotions, 24 actors, five folds. Every actor is scored by a model that never heard them.

| Model | Accuracy | 95% interval | On the most confident 60% |
| --- | --- | --- | --- |
| CNN, trained from scratch | 60.4% | 56.1% to 64.5% | 73.5% |
| WavLM Base+, fine-tuned | 74.3% | 70.4% to 78.1% | 90.3% |
| Four feature sets combined | 82.6% | 77.8% to 87.0% | 94.3% |
| Same, scaled to each speaker (60 clips each) | **89.6%** | 85.6% to 93.1% | 98.0% |

![RAVDESS accuracy per actor, and accuracy when the model may skip clips](docs/figures/ravdess.png)

The CNN has 909,193 parameters and was trained only on RAVDESS. WavLM Base+ was pretrained by Microsoft on unlabelled speech; I fine-tuned it on CREMA-D and TESS, then on the RAVDESS training actors. The last column lets each model skip the 40% of clips it is least sure about.

The combined model mixes learned features from Whisper, WavLM Large and HuBERT with 88 hand-made measurements of pitch, loudness and voice quality (eGeMAPS). The encoders stay frozen and only small classifiers are trained. The mix for each fold is picked on the other actors. The measurements alone are weak, and a check without them scored about the same.

The best comparable published result I could check is about 82%, level with the 82.6% row. A 2026 paper reports 90.8% with a much larger model whose training data is not public.

### Full metrics

| | Nothing known about the speaker | Scaled to the speaker |
| --- | --- | --- |
| Accuracy | 82.6% | 89.6% |
| Average recall | 82.3% | 89.5% |
| Macro F1 | 82.3% | 89.6% |
| Weighted F1 | 82.8% | 89.6% |
| Lowest and highest actor | 50% to 97% | 60% to 98% |

F1 for each emotion:

| Emotion | Clips | Nothing known | Scaled to the speaker |
| --- | --- | --- | --- |
| Disgust | 192 | 89.8% | 94.6% |
| Angry | 192 | 90.8% | 93.2% |
| Surprise | 192 | 86.7% | 92.5% |
| Happy | 192 | 83.3% | 92.2% |
| Neutral | 96 | 75.9% | 89.9% |
| Fear | 192 | 82.9% | 88.7% |
| Calm | 192 | 81.3% | 87.3% |
| Sad | 192 | 68.0% | 78.6% |

![Which emotions the model mixes up, before and after scaling to the speaker](docs/figures/emotions.png)

Sad is the weakest. It is most often heard as calm, and calm as sad.

### Scaling to the speaker

People differ in how high, breathy or tense their normal voice is. The last row removes that by rescaling every feature with the speaker's own clips. It needs no labels, but it does use recordings of the test speaker, so compare it only with other methods that adapt to the speaker.

![Accuracy by number of clips from the new speaker, and by which clips they are](docs/figures/speaker.png)

Ten random clips are enough for 86%. The clips must cover a mix of emotions. Scaled from calm and neutral clips alone, accuracy falls to 66%, well below not scaling at all. RAVDESS gives every actor the same balanced set, which real recordings will not.

### On a phone line

Calls lose most of the high and low sound. I passed the same clips through a simulated phone line (300 to 3400 Hz, 8-bit G.711) and scored the same models without retraining.

| Model | Studio audio | Phone audio |
| --- | --- | --- |
| Four feature sets combined | 82.6% | 79.0% |
| Same, scaled to each speaker (60 clips each) | 89.6% | 88.3% |

These are still acted clips. The simulation leaves out background noise, echo and dropped audio, and real callers are mostly calm, which is the case where speaker scaling does badly.

## Demo

[demo/app.py](demo/app.py) is a Streamlit page where six RAVDESS actors call a real estate agency. For each call, Whisper base writes down the words and the emotion model names the emotion from the voice. A small language model then answers a customer question with that emotion in mind, and [Piper](https://github.com/OHF-Voice/piper1-gpl) reads the answer aloud.

The demo runs on Whisper features alone. Once it knows a speaker from 60 unlabelled clips it is right **89%** of the time (1,278 of 1,440 clips, 24 actors). On first hearing it is right 83% of the time (1,197 of 1,440). The page shows both.

The six actors and clips were drawn at random, and the demo model never trained on those actors. It gets all six right once it knows the speaker. On first hearing it gets five, and hears the sad caller as happy. RAVDESS actors only read fixed sentences, so the customer questions are made up.

[Qwen2.5 1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) writes the replies. For an angry, sad, worried, surprised or disgusted caller, a fixed opening line comes first.

To host it on [Streamlit Community Cloud](https://share.streamlit.io), create an app from this repository with `demo/app.py` as the main file. Python 3.12 and 3.14 both work. The page opens with answers saved from an earlier run of the same models (`demo/record.py`). A switch runs the models live, which first downloads about 2.2 GB to the server. Each step loads its model in a separate process and then exits, to stay inside the free limits of 2.7 GB of memory and two cores. Streamlit slows an app down for a few hours if it runs them too often.

### Adapting during a call

A real call does not start with 60 clips of the caller, so I also tried adapting as the clips arrive. The demo does not use this. The usual way is to subtract a person's average clip, which fails when most of their clips share one mood: a calm caller's average is calm, so calm disappears. Here each phrase first gives up what its guessed emotion usually adds, and only the rest counts as the speaker's own voice. The guesses and the voice are refined together, from the first phrase on.

I tested this by playing 20 clips from each unheard RAVDESS actor in order and scoring each clip with only the clips so far. Whisper features only, settings picked on other actors, ten random orders per actor.

| Order of the clips | No adapting | Average subtracted | This method |
| --- | --- | --- | --- |
| Mixed moods | 82.8% | 79.0% | **84.7%** |
| 70% calm or neutral | 83.1% | 57.0% | 83.6% |
| First eight calm or neutral | 82.3% | 55.5% | 83.4% |

The gain over not adapting is clear only for mixed moods (95% interval 0.4 to 3.3 points). On the calm orders it is too small to call. What the method does reliably is avoid the collapse.

## Limits

- All six corpora are acted speech. Real calls will be harder.
- RAVDESS, CREMA-D and TESS were reused across three methods, so their results are exploratory. EmoDB, MESS and AlbEmo were scored once.
- MESS contains only three of the six emotions studied. Its emotions are read from the letter in each file name.
- Rescaling needs a batch of unlabelled clips from the new corpus or speaker, and for a speaker they must span several emotions.
- This is a research prototype. It should not be used to make decisions about people.

## Install

Python **3.10 or 3.11** is required (3.11 recommended). From a terminal with Python and Git installed:

```sh
python -m pip install "git+https://github.com/metal-carp2/Sentiment-Analysis-Model.git"
emotion-session --help
```

The model is included; no training or separate model download is needed. This installs from GitHub, not PyPI. The PyTorch version is tested on macOS (Apple silicon) with Python 3.11; Windows and Linux have not been re-tested since the move from TensorFlow. Linux may require the system PortAudio package for microphone capture. PyTorch is a large install.

### Conda

From a checkout, `environment.yml` pins Python 3.11, installs the native audio libraries that sounddevice and soundfile need, and installs this package:

```sh
conda env create -f environment.yml
conda activate speech-emotion
emotion-session --help
```

`environment-research.yml` builds a separate `speech-emotion-research` environment that additionally covers the recovered utilities under `project/`. It pulls in Whisper and ffmpeg, so prefer `environment.yml` unless you are running those scripts.

If you installed a version from before the PyTorch port, rebuild the environment. TensorFlow model bundles no longer load.

For your existing checkout and virtual environment:

```powershell
git pull
uv pip install --python .venv\Scripts\python.exe .
.\.venv\Scripts\emotion-session.exe record --name first-session --seconds 60
```

## The app

The repository still includes the original terminal app. It records up to a minute of audio and reports a timeline of emotions, and nothing leaves your computer.

```sh
emotion-session record --name morning --seconds 60
emotion-session report morning
```

It uses a small IEMOCAP model that scores 36% on eight emotions, against 30% for always guessing the most common one. Treat it as a demo. [docs/app.md](docs/app.md) is the manual, and [docs/iemocap.md](docs/iemocap.md) covers that model, including how adding text raises it to 42%.

## Reproduce

The tests and the IEMOCAP results need nothing beyond the repository:

```sh
python -m pip install -e .
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The study needs the corpora, which are not included. Put them in a `data` folder outside the repository, laid out as in [research/corpora.py](research/corpora.py), with [WavLM Base+](https://huggingface.co/microsoft/wavlm-base-plus) in `data/wavlm-base-plus`.

```sh
python research/voting.py --data ../data
python research/benchmark.py --data ../data --model cnn --only --epochs 60
python research/benchmark.py --data ../data --model wavlm
python research/summarize.py --data ../data
python research/speaker.py --data ../data
python research/ensemble.py --data ../data
python research/speaker_checks.py --data ../data
python research/phone.py --data ../data
python research/figures.py
```

The last four also need [Whisper large-v3](https://huggingface.co/openai/whisper-large-v3), [WavLM Large](https://huggingface.co/microsoft/wavlm-large) and [HuBERT Large](https://huggingface.co/facebook/hubert-large-ll60k) in `data/whisper-large-v3`, `data/wavlm-large` and `data/hubert-large`. I ran them on a rented RTX 4090, where they take a few minutes.

On an M4 MacBook with 16 GB, the voting study takes about 5 minutes once features are saved, and one WavLM run takes 2 to 3 hours.

| Corpus | Language | Speakers | License |
| --- | --- | --- | --- |
| [RAVDESS](https://zenodo.org/records/1188976) | English | 24 | CC BY-NC-SA 4.0 |
| [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D) | English | 91 | Open Database License |
| [TESS](https://doi.org/10.5683/SP2/E8H2MF) | English | 2 | CC BY-NC-ND 4.0 |
| [EmoDB 2.0](https://zenodo.org/records/17651657) | German | 10 | CC BY 4.0 |
| [MESS](https://zenodo.org/records/7378320) | English | 6 | CC BY 4.0 |
| [AlbEmo](https://zenodo.org/records/21638085) | Albanian | 10 | CC BY 4.0 |

## Code

- `research/`: the cross-corpus study. `voting.py` is corpus voting, `transfer.py` and `rehearsal.py` the two earlier methods, `metrics.py` the promise gap and kept coverage, `benchmark.py` the fine-tuned RAVDESS models, `speaker.py` and `ensemble.py` the combined model and speaker scaling.
- `demo/`: the support call demo. `voice.py` is the emotion model, `agent.py` the speech to text and replies, `app.py` the page. `research/live.py` tests the live adapting and fits the demo's classifier.
- `docs/`: the study plan, related work, saved results and figures.
- `speech_emotion/`: the installed package and the only code shipped in the wheel. `cli.py` defines the `emotion-session` commands, `menu.py` the interactive menu, `sessions.py` the backend-independent analysis and reporting, `models.py` the shared preprocessing and prediction, and `network.py` the PyTorch network and its file format.
- `live_emotion.py`: bounded microphone buffer, quiet-window gating, and WAV replay.
- `emotion_model.py`: compatibility shim re-exporting `speech_emotion.models` for the original scripts.
- `test_audio.py`: recording and whole-file testing.
- `project/dependencies/multimodal_sentiment/construct_model.py`: training loop shared by every script.
- `project/dependencies/multimodal_sentiment/train.py`: trains the audio model the app ships.
- `project/dependencies/multimodal_sentiment/evaluate.py`: cross-validation, calibration and disagreement analysis.
- `project/dependencies/multimodal_sentiment/figures.py`: draws the IEMOCAP graphs.
- `project/dependencies/multimodal_sentiment/extract_corpus.py` and `train_corpus.py`: features and speaker-disjoint training for RAVDESS, TESS, CREMA-D and SAVEE. The audio is not included; pass `--audio-root` to point at your copy. Not yet run end to end in PyTorch.
- `speech_emotion/model/`: single trained model and metadata, shipped with the package.
- `project/dependencies/multimodal_sentiment/compile_dataset.py`: optional original IEMOCAP/text compiler, now using compatible 40-MFCC means; not needed to run or retrain from the supplied CSV. It still requires additional research dependencies.
- `project/main.py` and the other recovered utilities: original Whisper/transcription experiments; `emotion-session record` is the supported session entry point; `live_emotion.py` remains available for continuous estimates.

To reproduce training without overwriting the shipped model:

```sh
python project/dependencies/multimodal_sentiment/train.py --output work/retrained-model
```

To reproduce the results and graphs (about a minute on an M4):

```sh
python project/dependencies/multimodal_sentiment/evaluate.py
python project/dependencies/multimodal_sentiment/figures.py
```

The `train.py` output folder must not already exist. Raw dataset archives were not used for this training run; the supplied prepared CSV was used directly. `train.py` uses audio only; `evaluate.py` also uses the text embeddings.
