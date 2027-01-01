# Related work and the open question

From a targeted search in January 2027, read at abstract level. It is not a systematic review.

## Already done

| Topic | Paper | What it covers |
| --- | --- | --- |
| Pretrained speech models across corpora | [Alasaaf et al. 2026](https://consensus.app/papers/details/w:0165f6cd-ba9e-4b7a-bff7-a0b54af3efab/) | CREMA-D, RAVDESS, SAVEE and TESS, the same four corpora indexed here. About 58% recall on unseen corpora. |
| Cross-corpus at scale | [Ito et al. 2026](https://consensus.app/papers/details/w:3e0d617f-42de-452d-9712-c33d43d4d757/) | Ten datasets, trained on each and tested on the other nine. |
| Language or corpus effects | [Babar et al. 2026](https://consensus.app/papers/details/w:45ff023e-81cc-4f5e-b158-0ff144a12838/) | Eight corpora. Corpus differences matter more than language. |
| Calibration and abstention on IEMOCAP | [Laxmi et al. 2026](https://consensus.app/papers/details/w:4f2ca4c8-a076-402a-8b52-308bf3c4f7b5/) | Temperature scaling and abstention within one corpus. |
| Uncertainty and human disagreement | [Byalal et al. 2026](https://consensus.app/papers/details/w:e550b394-8d17-468e-bd1d-babfd3347946/) | Correlation of 0.29 with annotator entropy on IEMOCAP. |
| Uncertainty on bad audio | [Schrüfer et al. 2024](https://consensus.app/papers/details/w:a894b7df-9aae-4b73-90fa-1d651183db59/) | Corrupted signals and non-speech. |
| Prediction sets across datasets | [Jia et al. 2025](https://consensus.app/papers/details/w:bcebf51b-d3eb-4bab-bc9e-eb913887037a/) | Statistical guarantees, with cross-dataset tests. The closest neighbour. |

## The gap

Cross-corpus papers mostly report accuracy. Calibration papers mostly stay inside one corpus. We did not find one that measures both for discrete emotions in a leave-one-corpus-out design:

> When a speech emotion model meets a corpus it has never heard, does its confidence still tell you which answers to skip, and can calibrating on *other* corpora repair it?

Outside speech, [Ovadia et al. 2019](https://consensus.app/papers/details/w:eb7e1f35-653c-4cf7-bf09-e1643a78af34/) found that calibration fitted on familiar data falls short under dataset shift, which is the result to test against.

## What this repository shows so far

- Within IEMOCAP, calibration works: error falls from 0.115 to 0.013.
- On three RAVDESS clips the shipped model is confidently wrong. That motivates the question but is not evidence for an answer.

## The experiment that would answer it

1. Hold out each of RAVDESS, TESS, CREMA-D and SAVEE in turn and train on the rest, over several seeds.
2. Fit temperature on speakers from the training corpora, then again on a whole extra held-out corpus.
3. Report recall, calibration error and accuracy against coverage on the unseen corpus.

TESS has two speakers and SAVEE has four, so results on those two need wide error bars.
