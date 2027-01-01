# Related work

Targeted search, January 2027. Papers marked * were read only as abstracts.

## RAVDESS speech, 8 emotions, unheard speakers

| Work | Accuracy | Protocol |
| --- | --- | --- |
| [Luna-Jiménez et al. 2022](https://doi.org/10.3390/app12010327) | 81.8% | 5 actor folds, fine-tuned XLSR wav2vec 2.0. The folds used here. |
| [CAMuLeNet 2024](https://arxiv.org/abs/2406.08931) | 82.3% | 10 speaker folds |
| [EmoBox 2024](https://arxiv.org/abs/2406.07162) | 75.9% | 4 speaker folds, Whisper large-v3 |
| [VoxEmo 2026](https://arxiv.org/abs/2603.08936) | 90.8% | 4 speaker folds, Qwen2-Audio with LoRA. Its training data is undisclosed, so overlap with RAVDESS cannot be ruled out. |

Folds differ between rows, so small differences mean little. On CREMA-D, human listeners given audio only chose the intended emotion [40.9%](https://doi.org/10.1109/TAFFC.2014.2336244) of the time.

## Ideas tried to raise accuracy

- [MEDUSA 2025](https://arxiv.org/abs/2506.09556), first in an Interspeech 2025 emotion challenge, combines WavLM, HuBERT and Whisper. The combined model here uses the same three families.
- [A second entry](https://arxiv.org/abs/2506.02088) found Whisper the strongest single encoder and added prosody features. Whisper was strongest here too. Prosody made no clear difference.
- [Babar et al. 2026](https://arxiv.org/abs/2612.10494)* rescale each corpus without labels. Speaker scaling applies that step to one person at a time. Scaling features by speaker is an old practice in this field and is not a new method.
- [Diatlova et al. 2024](https://arxiv.org/abs/2405.04485) found label smoothing lowered F1.
- [Luna-Jiménez et al. 2022](https://doi.org/10.3390/app12010327) add facial action units to the voice and go from 81.8% to 86.7% on the folds used here.

## Knowing when to skip a clip

- [Sridhar and Busso 2019](https://doi.org/10.21437/Interspeech.2019-1842) set reject thresholds for a target risk in speech emotion recognition, within MSP-Podcast.
- [Jia et al. 2025](https://arxiv.org/abs/2503.22712) calibrate prediction sets on IEMOCAP and test on TESS. Standard conformal coverage falls below target there. They output sets of emotions; they do not skip clips.
- [AffectBridge-UQ](https://github.com/Mind-Twister-Wizard/AffectBridge-UQ), an unpublished 2026 repository, holds out corpora including the three used here, sets an accept threshold on source data and reports risk on the unseen corpus. It makes no accuracy promise and does not calibrate on held-out corpora. This is the closest work we found.
- [Schrüfer et al. 2024](https://arxiv.org/abs/2407.01143) test uncertainty on corrupted audio and non-speech.
- [Alasaaf et al. 2026](https://arxiv.org/abs/2612.22057)* measure accuracy across CREMA-D, RAVDESS, SAVEE and TESS with frozen encoders.

Calibrating on held-out domains is an established idea outside speech: [Gong et al. 2021](https://arxiv.org/abs/2104.00742), [Yu et al. 2022](https://arxiv.org/abs/2206.02757), [Wald et al. 2021](https://arxiv.org/abs/2102.10395), [Kamath et al. 2020](https://arxiv.org/abs/2006.09462), and [Duchi et al. 2024](https://arxiv.org/abs/2403.16336), whose leave-one-environment-out procedure is the nearest to ours.

## Selective answers under shift, outside speech

- [Srivastava et al. 2023](https://arxiv.org/abs/2311.16766)* show that referral of uncertain cases fails on medical images from new sites, and repair it in part.
- [Kamath et al. 2020](https://arxiv.org/abs/2006.09462) report coverage at a fixed accuracy for question answering on new domains. Kept coverage differs in counting zero when a cut-off chosen in advance misses its target.
- [Babar et al. 2026](https://arxiv.org/abs/2612.10494)* find that rescaling each corpus without labels adds 4.8 to 10.3 points in cross-corpus emotion recognition. That step is used here.

## What is left open

We found no peer-reviewed speech emotion study that sets a skip threshold on source corpora for a stated accuracy and then reports the accuracy delivered on an unseen corpus, or that fits the threshold on leave-one-source-corpus-out predictions. We could not open two recent papers that might overlap: EMT-DS (IEEE TAC 2026) and [SURBN](https://www.sciencedirect.com/science/article/abs/pii/S0950705126017466).

This project measures that, and tests whether the known held-out-domain idea fixes it. The promise gap in [protocol.md](protocol.md) is a one-sided relative of conformal coverage gap, put in terms a developer can use.
