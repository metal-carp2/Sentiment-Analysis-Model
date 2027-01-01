# Study plan

Written and committed before any cross-corpus result was computed. Changes after that are listed at the bottom.

## Question

An emotion model can skip clips it is unsure about. Developers pick the cut-off on data they have. Does that cut-off still work on a corpus the model has never heard, and can it be fixed using only the training corpora?

## Data

RAVDESS (24 actors), CREMA-D (91 speakers) and TESS (2 speakers), with the six emotions all three share: angry, disgust, fear, happy, neutral, sad. Each corpus is the unseen target once; the other two are the sources. Five seeds.

Source speakers are split into train, early stopping, calibration and home test. TESS speakers always stay in training because there are only two.

## Promise gap

Pick a promised accuracy, for example 80%. On the calibration clips, find the lowest confidence cut-off whose accepted clips reach it. Apply that cut-off elsewhere and measure the accuracy delivered.

Promise gap = mean over promises of max(0, promised - delivered), for promises of 60, 65, ... 95%.

A promise that cannot be met on the calibration clips, or that accepts fewer than 20 of them, counts as "never answer". A cut-off that accepts no target clips has a gap of 0 and a coverage of 0, so coverage is always reported next to the gap.

Also reported: unweighted recall, calibration error, and normalized AURC (Cattelan and Silva, 2023) for how well confidence ranks errors.

## Ways to set the cut-off

1. **Home**: unseen speakers from the source corpora. This is normal practice.
2. **Crossed**: train on source A and score source B, then the reverse, and pool those scores. The cut-off is then set on corpus-shifted predictions, without touching the target. The deployed model still trains on both sources.

Each is run with and without standardizing features per corpus, which uses unlabelled target clips.

## Predictions

- H1: with home cut-offs, the gap on the unseen corpus is larger than on the home test speakers.
- H2: crossed cut-offs give a smaller gap on the unseen corpus than home cut-offs.

H2 fails if the gap is not smaller on at least two of three targets for the main model (WavLM features, no standardization). If crossed cut-offs win only by answering almost nothing (under 5% coverage), that counts as a failure too.

## Accuracy benchmark

Separate from the study: 8-emotion RAVDESS with five actor-disjoint folds. Settings are chosen on validation actors inside the training folds, never on test actors.

## Changes

### Second method: rehearsal (1 January 2027)

Added after seeing the first results in `transfer.json`, and written before running this method. The target corpora are therefore no longer fresh, and this part is exploratory. Settings below are fixed in advance and not tuned on target labels.

What the first run showed: crossed cut-offs cut the gap mostly by refusing to answer. Without per-corpus scaling they answered 2% of RAVDESS clips on average.

Rehearsal treats each source corpus as if it were the unseen one and runs the full procedure on it:

1. Standardize each corpus with its own unlabelled clips.
2. Train three probes on low, middle and high WavLM layers and average them.
3. Adapt: twice, take clips from the unseen corpus where all three probes agree, keep the more confident half for each predicted class, and retrain with those predictions as labels.
4. On the rehearsal corpora, where labels are known, fit a logistic model of whether the prediction is right. Inputs: confidence, margin, number of agreeing probes and the spread between probes.
5. Repeat steps 1 to 3 on the real target, score it with the model from step 4, and use cut-offs set on the rehearsal scores.

Steps 1 and 3 use target audio but never target labels.

The gap alone rewards silence, so a second measure is added. **Kept coverage**: mean over promises of the share of clips answered, counting zero whenever the accuracy delivered is more than 2 points below the promise.

- H3: rehearsal has higher kept coverage than both home and crossed cut-offs (each with per-corpus scaling) on at least two of three targets.
- H4: adaptation (step 3) raises recall on at least two of three targets over the same probes without it.

### Outcome of the second method

Means over five seeds, in `rehearsal.json`. All rows use per-corpus scaling and the three-probe average.

| Unseen corpus | Recall before / after adaptation | Kept coverage: home | crossed | rehearsal |
| --- | --- | --- | --- | --- |
| RAVDESS | 0.684 / 0.678 | 0.250 | 0.041 | 0.138 |
| CREMA-D | 0.470 / 0.402 | 0.000 | 0.000 | 0.000 |
| TESS | 0.753 / 0.817 | 0.893 | 0.007 | 0.007 |

- H3 fails. Rehearsal beats both other cut-offs on no target.
- H4 fails. Adaptation raises recall on TESS only and costs 7 points on CREMA-D.
- Without adaptation, crossed cut-offs reach 0.478 kept coverage on RAVDESS against 0.250 for home cut-offs, but lose on TESS (0.406 against 0.731).

Likely reason: difficulty differs more between corpora than two rehearsals can show. Probes trained on TESS alone score 51% on RAVDESS, against 67% for probes trained on both sources, so rehearsal is too pessimistic there. Nothing tested scores above about 47% on CREMA-D, so rehearsal is too optimistic there. With three corpora only two rehearsals are possible.

### Third method: corpus voting (1 January 2027)

Written before any score was computed on the three corpora added here: EmoDB 2.0 (German, 10 speakers, the 535 clips marked gold standard), MESS (English, 6 speakers) and AlbEmo (Albanian, 10 speakers). Only the six shared emotions are used. MESS has three of them, because its fourth, calm, is not neutral.

With six corpora, each target has five sources and so five rehearsals instead of two. Adaptation is dropped because it failed above. Settings are fixed in advance.

1. Standardize each corpus with its own unlabelled clips.
2. Train one joint probe on all sources. It makes the prediction.
3. Train one expert probe per source corpus. None has heard the target.
4. Vote share: the average probability the experts give to the joint prediction, counting only experts whose corpus contains that emotion.
5. Leave out each source in turn, repeat steps 2 to 4 on it, and fit a logistic model of whether the joint prediction is right. Inputs: joint confidence, vote share, and the vote share averaged over the whole corpus, which is a label-free sign of how hard that corpus is. Corpora count equally.
6. Cut-offs come from rehearsal scores made by a logistic model that did not see that corpus.

Compared with home cut-offs, and with crossed cut-offs from the same five rehearsals with corpora counting equally. Five seeds.

- H5: corpus voting has higher kept coverage than both, on at least two of the three new corpora.
- H6: averaging the joint probe with the experts gives higher recall than the joint probe alone on at least two of the three new corpora.

Results on RAVDESS, CREMA-D and TESS are also reported, but those corpora were already used for the two methods above and do not count towards H5 or H6.

### Outcome of the third method

Means over five seeds, in `voting.json`.

| Unseen corpus | Recall: joint / blended | Kept coverage: home | crossed | voting |
| --- | --- | --- | --- | --- |
| EmoDB (new) | 0.821 / 0.817 | 0.812 | 0.709 | 0.640 |
| MESS (new) | 0.752 / 0.757 | 0.726 | 0.676 | 0.645 |
| AlbEmo (new) | 0.574 / 0.597 | 0.088 | 0.082 | 0.311 |
| RAVDESS | 0.685 / 0.688 | 0.250 | 0.250 | 0.250 |
| CREMA-D | 0.521 / 0.515 | 0.000 | 0.001 | 0.016 |
| TESS | 0.757 / 0.775 | 0.731 | 0.639 | 0.629 |

- H5 fails. Voting wins on one new corpus of three, AlbEmo, where it wins on all five seeds.
- H6 passes on two of three, MESS and AlbEmo. The gains are 0.5 and 2.3 points, so the MESS result is small.

Not predicted in advance: averaged over all six corpora, voting keeps 73% of its promises against 56% for home cut-offs, and the promise gap falls from 0.053 to 0.024. It answers 60% of clips against 76%. It helps where home cut-offs break and costs coverage where they already hold. RAVDESS is not helped at all.

## RAVDESS with frozen encoders and speaker scaling (1 January 2027)

Exploratory. This was not planned in advance, and RAVDESS had been used for everything above.

- Features: mean and spread over time of Whisper large-v3, WavLM Large and HuBERT Large, averaged over early, middle or late layers, plus eGeMAPS. Each feeds a logistic regression. Some of these fits stop at 300 iterations before fully converging.
- Selection: for each test fold, a greedy search picks the mix of models from four-way cross-validation among the other actors. Test actors take no part in it.
- Two results were scored: 82.6% with nothing known about the speaker, and 89.6% after scaling each speaker by their own 60 clips.
- For smaller samples, the speaker's spread is blended with the typical spread of training actors, weighted as if it were ten clips. That weight was fixed without tuning. Each figure averages five random draws: 78.0% with 3 clips, 82.5% with 5, 86.2% with 10, 88.5% with 20 and 89.2% with 40.

Checks run afterwards, with a plain average of the three encoders (`speaker_checks.json`). They chose nothing.

| Check | Accuracy |
| --- | --- |
| All 60 clips | 89.0% |
| Also adding eGeMAPS | 88.6% |
| Whisper alone | 88.8% |
| Scaled without angry, fearful or happy clips | 85.8% |
| Scaled from angry clips only | 66.0% |
| Scaled from calm and neutral clips only | 65.6% |
| Training labels shuffled | 10.1% |

Adding the other five corpora to the training data was also tried, on two of the five folds, using validation actors only. It lowered accuracy from 87.6% to 83.5% with speaker scaling, and from 79.2% to 74.3% without it (there, each corpus was centred first). It was left out.

Each RAVDESS actor has the same balanced set of emotions, so the average of their clips is a good neutral point. Speaker scaling gains from that balance, and the two single-mood rows show what happens without it.

Phone audio (`phone.json`): clips were cut to 300 to 3400 Hz at 8 kHz and passed through 8-bit mu-law. The mix of models was the one already saved, so nothing was chosen. Training on phone audio as well made little difference: 79.4% against 79.0% without speaker scaling, 87.9% against 88.3% with it.

### Adapting during a call

Exploratory, on Whisper features alone (`live.json`, from `research/live.py`). Clip n is scored from clips 1 to n. Each feature is put in units of the typical spread within a speaker. The speaker's offset is the mean of the clips minus the mean offset of each clip's guessed emotion, shrunk by n/(n + prior). Guesses are recomputed for a few rounds and mixed with the unadapted ones by n/(n + trust). Prior, rounds and trust come from four-way cross-validation among the other actors of each fold, averaged over the three orders. The same RAVDESS actors were used for the results above, so this needs a fresh corpus to confirm.

Over the first five clips of a mostly calm order the method is slightly below not adapting (81.2% against 82.9%). Over the last ten it is above (85.3% against 83.4%).

Four groups of clips in the corpora are exact duplicates. None crosses speakers. Three are CREMA-D pairs with different emotion labels, an error in that dataset.
