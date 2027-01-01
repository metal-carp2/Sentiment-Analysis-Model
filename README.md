# Speech Emotion Session

Speech emotion recognition in PyTorch: a terminal app that records up to a minute of audio and reports an emotion timeline, plus the training and evaluation code behind it. Everything runs locally.

![Accuracy of the audio, text and fused models](docs/figures/model_comparison.png)

| Cross-validated accuracy | 8 emotions (1,022 clips) | 4 emotions (684 clips) |
| --- | --- | --- |
| Always guess the most common | 30.0% | 36.5% |
| Audio only (what the app ships) | 36.2% | 49.9% |
| Text only | 36.7% | 46.5% |
| **Audio + text** | **42.4%** | **55.0%** |

The app runs the 8-emotion **audio** model, because it has no transcript at run time. The fused model is a research result and is not in the app yet. This is a working prototype, not a reliable emotion detector.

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

## Interactive menu

Run `emotion-session` with no arguments for a menu covering the common tasks, so nothing has to be remembered:

```sh
emotion-session
```

```
  1) Record a new session
  2) Read a past session report
  3) Analyze a recording
  4) Choose a model
  q) Quit
```

The header shows the recordings folder, how many sessions are stored, and which model is selected. Option 3 accepts either a past session's `audio.wav` or any WAV on disk, so one recording can be re-scored after option 4 points somewhere else. Option 4 takes a model bundle directory or a `module:factory` backend; a backend is imported and called, so only select one you trust.

The menu runs the same commands documented below, so session names, duration limits and stored files are identical either way. Use `emotion-session menu --sessions-dir PATH` for a different folder. Non-interactive shells still require an explicit command.

## Record and review sessions

```sh
emotion-session record --name morning --seconds 60
emotion-session record --name afternoon --seconds 30
emotion-session list
emotion-session report morning
```

Wait for **Recording. Speak now**. Ctrl+C ends early and analyzes what was captured. Duration is limited to 1-60 seconds. Each name must be unique; omitting `--name` generates one. The microphone is closed before analysis starts.

Each session creates a directory under `emotion-sessions/` in the current working directory:

- `audio.wav`: your recording.
- `report.txt`: readable timeline and summary.
- `report.json`: structured results, model metadata, and scores.

Use `--sessions-dir PATH` on any session command to choose a shared location. Audio and reports stay local and may contain private information; they are ignored by Git by default.

Reports analyze non-overlapping three-second windows, include any usable final partial window, and report quiet periods separately. Emotion percentages are the share of **analyzed time assigned to each label**, not the probability that you felt that emotion. Loud background sounds can exceed the simple RMS gate. Scores are not calibrated confidence.

```sh
emotion-session devices
emotion-session record --seconds 30 --device 1
emotion-session analyze samples/03-01-05-01-01-01-01.wav --name sample
```

Device indexes depend on your computer. `analyze` accepts audio up to 60 seconds. Sample files are in the Git checkout and have a [separate audio license](samples/README.md). Use `--window 5` to adjust report resolution or `--silence-threshold 0.0005` for quiet recordings.

## Replace the model

Recording and reporting depend only on a predictor interface. They do not contain model architecture or feature extraction logic.

**Same 40-MFCC feature pipeline:** supply a folder with `model.pt` (written by `speech_emotion.network.save_bundle`) and `metadata.json`, unique `labels`, `sample_rate: 16000`, `n_mfcc: 40`, `aggregation: "mean_over_time"`, and `audio_normalization: "peak"`. The network takes `(batch, 40)` MFCC means, carries its own training normalization, and returns one logit per label. Use the bundled metadata as a reference.

```sh
emotion-session record --seconds 60 --model /path/to/model-bundle
```

**Different features, labels, or framework:** provide an installed Python module with a factory, then select it explicitly:

```sh
emotion-session record --seconds 60 --backend my_emotion_backend:create --model /path/to/artifacts
```

The factory receives a `Path` (or `None`) and returns an object with:

```python
class Predictor:
    labels = ["neutral", "happy", "sad"]
    metadata = {"model_id": "my-model-v1"}  # JSON-serializable

    def predict(self, audio, sample_rate):
        # audio is a mono float32 NumPy array; perform your own resampling,
        # feature extraction, normalization, and model inference here.
        return {"scores": {"neutral": 0.7, "happy": 0.2, "sad": 0.1}}

def create(model_path):
    return Predictor()  # Load your artifacts here.
```

This is an interface example, not a trained classifier. Scores must be finite values in [0, 1], sum to one, and match the declared labels. Only use backend modules you trust: selecting one executes Python code. Audio+text models can transcribe inside their backend. No changes to session storage or reports are required. Incompatible preprocessing metadata is rejected by the default backend.

For training, `speech_emotion/network.py` defines the model, `construct_model.py` holds the training loop and `train.py` handles the supplied CSV. Saved normalization, feature extraction, and label order must stay consistent when retraining. Architecture changes alone do not establish improved accuracy; compare on held-out data.

## Development and validation

```sh
python -m pip install -e .
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Session tests cover duration limits, no overwrites, early stopping with partial audio, quiet windows, invalid backend scores, and report persistence. Menu tests cover selection handling, end of input, model choice, and the arguments each option runs. Physical microphone capture has not been exercised during automated validation.

## Model and data

The supplied CSV has 1,024 IEMOCAP clips. Two labelled `other` are dropped, leaving eight emotions. Each clip has 40 MFCC means, MiniLM sentence embeddings of its transcript, and the spread of annotator votes.

```mermaid
flowchart LR
  A[Audio, 16 kHz] --> B[40 MFCC means] --> C[Audio network]
  T[Transcript] --> E[MiniLM embedding, pretrained] --> F[Text network]
  C --> G[Average probabilities]
  F --> G
  G --> H[Temperature scaling] --> I[Emotion + confidence]
```

Both networks are small dense networks trained from scratch in PyTorch. MiniLM is a pretrained sentence encoder; its embeddings came with the dataset.

## Results

Every clip is scored by models that never saw its transcript, using 5-fold cross-validation repeated 5 times. Error bars are 95% intervals that resample whole transcripts. Speaker identities are missing from this data, so these numbers are **not speaker-independent** and should not be compared directly with papers that are.

**Adding text helps.** Fusion beats audio alone by 6.3 points on 8 emotions (95% interval 4.2 to 8.3) and 5.1 points on 4 (2.8 to 7.6).

**Rare emotions are not learned.** Fear (12 clips), surprise (19) and happy (63) are almost never predicted, and anger is often read as frustration.

![Confusion matrices](docs/figures/confusion.png)

**Confidence can be made honest on familiar data.** Temperature scaling cuts calibration error from 0.115 to 0.013. Answering only the most confident quarter of clips raises 4-emotion accuracy from 55% to 75%.

![Calibration and accuracy against coverage](docs/figures/confidence.png)

**The model's doubt barely matches human doubt.** Its uncertainty correlates only weakly with annotator disagreement (0.11), and disagreement between the audio and text networks does not track it at all (-0.02).

![Model uncertainty against annotator disagreement](docs/figures/disagreement.png)

**More data would still help.** Accuracy is still rising at the full dataset size.

![Learning curve](docs/figures/learning_curve.png)

### Known failure: other recordings

The shipped audio model labels all three bundled RAVDESS samples "angry", including the neutral and happy ones, with scores of 52-64%. Their features sit 4 to 5 standard deviations from the training data. The earlier TensorFlow model also got two of the three wrong. Three clips prove nothing on their own, but expect poor results on audio unlike IEMOCAP.

![Waveforms, mel spectrograms and model scores for the samples](docs/figures/samples.png)

*Derived from RAVDESS recordings; see [samples/README.md](samples/README.md) for the audio license.*

### Move from TensorFlow to PyTorch

The port was checked on the original 155-clip test split, where the same architecture scored 32.3% in TensorFlow and 32.9% in PyTorch, a difference of one clip. Cross-validation puts that model at 36.2%, so the original split was a hard one. Full numbers are in [docs/results.json](docs/results.json), and related work is in [docs/related_work.md](docs/related_work.md).

## Code and retraining

- `speech_emotion/`: the installed package and the only code shipped in the wheel. `cli.py` defines the `emotion-session` commands, `menu.py` the interactive menu, `sessions.py` the backend-independent analysis and reporting, and `models.py` the shared preprocessing and prediction, and `network.py` the PyTorch network and its file format.
- `live_emotion.py`: bounded microphone buffer, quiet-window gating, and WAV replay.
- `emotion_model.py`: compatibility shim re-exporting `speech_emotion.models` for the original scripts.
- `test_audio.py`: recording and whole-file testing.
- `project/dependencies/multimodal_sentiment/construct_model.py`: training loop shared by every script.
- `project/dependencies/multimodal_sentiment/train.py`: trains the audio model the app ships.
- `project/dependencies/multimodal_sentiment/evaluate.py`: cross-validation, calibration and disagreement analysis.
- `project/dependencies/multimodal_sentiment/figures.py`: draws the graphs above.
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

## Tests

From an activated environment:

```sh
python -m unittest discover -s tests -v
```

Validation covers audio input, silence gating, group-disjoint and speaker-disjoint splits, training, saving and loading, finite prediction scores, and the interactive menu. WAV replay is tested with real speech; a physical microphone recording was not performed during development.
