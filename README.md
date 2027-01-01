# Speech Emotion Recognition

This project began as a tool for spotting customer emotion on service calls. It is now research on a question that comes up when any emotion model leaves the lab: can you trust its confidence on voices and recordings it has never heard?

Emotion models can skip clips they are unsure about. A developer picks a confidence cut-off on familiar data, say one that gives 80% accuracy, and ships it. I measured what that cut-off delivers on a speech corpus the model has never heard, and tested three ways to repair it. The code is PyTorch.

![Accuracy promised against accuracy delivered on six unseen corpora](docs/figures/promises.png)

Each panel leaves one corpus out of training. Points below the dashed line are broken promises.

## Findings

Cut-offs break on new corpora. With two training corpora, a cut-off set for 80% accuracy delivered 54% on RAVDESS, 52% on TESS and 30% on CREMA-D. Training on five corpora and rescaling each corpus with its own unlabelled clips brings those to 71%, 84% and 58%.

Two repairs failed. Choosing the cut-off from cross-corpus predictions mostly made the model stop answering. Adapting to the new corpus with the model's own guesses helped TESS and cost 7 points of recall on CREMA-D.

The third, corpus voting, is a trade. Over six corpora it keeps 73% of promises, up from 56%, and answers 60% of clips, down from 76%.

![Promises kept, clips answered and kept coverage for three methods](docs/figures/tradeoff.png)

I wrote down a pass rule for voting before scoring it on three new corpora. It had to beat both other cut-offs on two of them and did so on one, so by that rule it did not pass. The plan, the rules and every outcome are in [docs/protocol.md](docs/protocol.md).

## Research gap

Earlier work has measured cross-corpus accuracy, set reject thresholds within one corpus, and tested prediction sets on a second corpus. I found no peer-reviewed speech emotion study that sets a skip threshold for a stated accuracy and then reports the accuracy delivered on an unseen corpus. Two recent papers that might overlap could not be opened. [docs/related_work.md](docs/related_work.md) has the details, including the closest work, an unpublished repository.

## What this adds

1. A measurement of that failure on six corpora in three languages: 13,061 clips from 143 speakers.
2. Two measures. The promise gap is the average shortfall between promised and delivered accuracy. Kept coverage is the share of clips answered, counting only promises that were kept, so a model cannot score well by staying silent.
3. Corpus voting. One small model per training corpus votes on each clip. None has heard the new corpus, so their agreement is evidence that the answer carries over. A second model learns from held-out training corpora how much agreement to ask for.

Calibrating on held-out domains is an existing idea from machine learning. The application to speech emotion and the voting signal are what this project adds, as far as my search could tell.

## Accuracy on RAVDESS

Eight emotions, 24 actors, five folds. Every actor is scored by a model that never heard them.

| Model | Accuracy | 95% interval | On the most confident 60% |
| --- | --- | --- | --- |
| CNN, trained from scratch | 60.4% | 56.1% to 64.5% | 73.5% |
| WavLM Base+, pretrained | 74.3% | 70.4% to 78.1% | 90.3% |

![RAVDESS accuracy per actor, and accuracy when the model may skip clips](docs/figures/ravdess.png)

The CNN has 909,193 parameters and was trained only on RAVDESS. WavLM Base+ was pretrained by Microsoft on unlabelled speech; I fine-tuned it on CREMA-D and TESS, then on the RAVDESS training actors. The last column lets each model skip the 40% of clips it is least sure about.

The best comparable published result I could check is about 82%, so WavLM here is behind the state of the art. A 2026 paper reports 90.8% with a much larger model whose training data is not public.

## Limits

- All six corpora are acted speech. Real calls will be harder.
- RAVDESS, CREMA-D and TESS were reused across three methods, so their results are exploratory. EmoDB, MESS and AlbEmo were scored once.
- MESS contains only three of the six emotions studied. Its emotions are read from the letter in each file name.
- Rescaling needs a batch of unlabelled clips from the new corpus.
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
python research/figures.py
```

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

- `research/`: the cross-corpus study. `voting.py` is corpus voting, `transfer.py` and `rehearsal.py` the two earlier methods, `metrics.py` the promise gap and kept coverage, `benchmark.py` the RAVDESS models.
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
