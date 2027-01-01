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
