# Using the app

Everything runs locally. Install steps are in the [README](../README.md#install).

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

Device indexes depend on your computer. `analyze` accepts audio up to 60 seconds. Sample files are in the Git checkout and have a [separate audio license](../samples/README.md). Use `--window 5` to adjust report resolution or `--silence-threshold 0.0005` for quiet recordings.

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
