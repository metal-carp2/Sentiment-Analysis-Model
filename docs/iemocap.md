# The original IEMOCAP model

This is the model the app ships. It is small, and it is separate from the cross-corpus study in the [README](../README.md).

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

| Cross-validated accuracy | 8 emotions (1,022 clips) | 4 emotions (684 clips) |
| --- | --- | --- |
| Always guess the most common | 30.0% | 36.5% |
| Audio only (what the app ships) | 36.2% | 49.9% |
| Text only | 36.7% | 46.5% |
| Audio + text | 42.4% | 55.0% |

![Accuracy of the audio, text and fused models](figures/model_comparison.png)

Every clip is scored by models that never saw its transcript, using 5-fold cross-validation repeated 5 times. Error bars are 95% intervals that resample whole transcripts. Speaker identities are missing from this data, so these numbers are **not speaker-independent** and should not be compared directly with papers that are.

Fusion beats audio alone by 6.3 points on 8 emotions (95% interval 4.2 to 8.3) and 5.1 points on 4 (2.8 to 7.6).

Fear (12 clips), surprise (19) and happy (63) are almost never predicted, and anger is often read as frustration.

![Confusion matrices](figures/confusion.png)

Temperature scaling cuts calibration error from 0.115 to 0.013. Answering only the most confident quarter of clips raises 4-emotion accuracy from 55% to 75%.

![Calibration and accuracy against coverage](figures/confidence.png)

The model's uncertainty correlates only weakly with annotator disagreement (0.11), and disagreement between the audio and text networks does not track it at all (-0.02).

![Model uncertainty against annotator disagreement](figures/disagreement.png)

The fusion settings were chosen by exploring on 85% of these same clips, so the fused score may be slightly high.

Accuracy is still rising at the full dataset size.

![Learning curve](figures/learning_curve.png)

### Known failure: other recordings

The shipped audio model labels all three bundled RAVDESS samples "angry", including the neutral and happy ones, with scores of 52-64%. Their features sit 4 to 5 standard deviations from the training data. The earlier TensorFlow model also got two of the three wrong. Three clips prove nothing on their own, but expect poor results on audio unlike IEMOCAP.

![Waveforms, mel spectrograms and model scores for the samples](figures/samples.png)

*Derived from RAVDESS recordings; see [samples/README.md](../samples/README.md) for the audio license.*

### Move from TensorFlow to PyTorch

The port was checked on the original 155-clip test split, where the same architecture scored 32.3% in TensorFlow and 32.9% in PyTorch, a difference of one clip. Cross-validation puts that model at 36.2%, so the original split was a hard one. Full numbers are in [results.json](results.json), and related work is in [related_work.md](related_work.md).
