# Decoding imagined hand movements from EEG

Can a simple decoder reliably distinguish imagined left and right-hand movements, and what factors influence its performance across individuals?

![Mu-band ERD at C3 and C4 for left vs right fist imagery](mu_erd_c3_c4-v1.png)

## Data
[PhysioNet EEG Motor Movement/Imagery dataset](https://physionet.org/content/eegmmidb/1.0.0/) (public): 64 channels, 160 Hz. Runs 4, 8 and 12, in which subjects imagine opening and closing the left or right fist. Subjects 1-20, 45 trials each.

## Method
- **Signal:** imagined movement weakens the 8–12 Hz mu rhythm over the opposite motor cortex (event-related desynchronization, ERD), so left-hand imagery shows up at electrode C4 and right-hand imagery at C3.
- **Decoder:** band-pass filter → Common Spatial Patterns (CSP) → log power → Linear Discriminant Analysis (LDA).
- **Evaluation:** 5-fold cross-validation, repeated over 10 different shuffles of the trials and averaged; a 200-shuffle permutation test for chance level.

## Results
| | Settings | Accuracy |
|---|---|---|
| Subject 1, untuned | 7–30 Hz, 0.5–2.5 s, 4 CSP filters | 66% |
| Subject 1, tuned | 8–12 Hz, 0.5–4 s, 2 CSP filters | 78% |
| Subject 2, untuned | 7–30 Hz, 0.5–2.5 s, 4 CSP filters | 88% |
| Subject 2, subject 1's tuned recipe | 8–12 Hz, 0.5–4 s, 2 CSP filters | 89% |

## Results across 20 subjects
![Accuracy for all 20 subjects](all_subjects-v3.png) 

I ran the same decoder (CSP + LDA, 7-30 Hz, 0.5-2.5s, 4 filters) on subjects 1-20 without changing any settings. The average accuracy was 58.7%, compared with 50% chance. Only 2 of 20 subjects decoded above 70%, while 12 scored under 60%, near chance, which means performance depends heavily on the person, and this simple decoder only works well for a few people.

Subject 1's tuned recipe averaged 56.4% across 20 subjects vs 58.7% for the default (paired t-test, t(19) = -1.11, p = 0.28): tuning on one person gave no reliable improvement across people.

## Where the decoder looks
![Subject 7 CSP patterns](csp_patterns_S007.png)
![Subject 6 CSP patterns](csp_patterns_S006.png)

For Subject 7, the decoder successfully focused on the motor cortex (C3 and C4), allowing it to capture genuine motor imagery signals reflected by a drop in the mu rhythm. In contrast, the strongest patterns for Subject 6 appeared along the front edge and sides of the scalp—regions heavily affected by eye movements and muscle activity. As a result, the decoder latched onto physiological noise instead of brain signals and performed no better than chance. This comparison is only two subjects, but it suggests one reason the decoder fails for many people---when the motor imagery signal is weak, CSP picks up whatever varies most, often eye and muscle noise. Checking the maps for all 20 subjects would test this.

## Which subjects decode above chance? (permutation test)

For each subject I shuffled the left/right labels 100 times and re-ran the decoder to see how often chance alone matched the real score. **4 of 20 subjects decoded significantly above chance (p < 0.05): S1, S2, S7 and S19.** The other 16 had p between 0.07 and 0.59. With 100 shuffles, p = 0.01 is the lowest possible value, and at p < 0.05 about 1 of 20 subjects would pass by luck alone, so 4 is more than chance would give but the exact count should be read loosely.

## Does artifact cleaning change the results? (ICA)

Eye blinks and muscle activity are much larger than the motor signal the decoder is looking for, and they spread to every electrode. To check whether they were helping or hurting, I used independent component analysis (ICA) to split each subject's EEG into 20 components, then removed:

1. the **blink** component (the one that best matched the forehead electrodes, Fp1/Fp2/Fpz), and
2. the blink plus the **4 strongest muscle** components.

Although ICA is unsupervised, fitting it on the entire recording before cross-validation allows information from held-out data to influence preprocessing. Future experiments will fit ICA exclusively on training recordings. 

![Raw vs. cleaned decoding accuracy for 20 subjects](ica_cleaning_20_subjects-v1.png)

| | Mean accuracy (n = 20) | Change | Paired t-test |
|---|---|---|---|
| Raw | 58.7% | | |
| Blink removed | 57.4% | −1.3 points | t(19) = −1.13, p = 0.27 |
| Blink + 4 muscle removed | 57.5% | −1.2 points | t(19) = −1.02, p = 0.32 |

**Cleaning made no reliable difference on average.** Two subjects show what that means:

- **S6 (worst decoder):** 42.7% raw → 46.0% cleaned, still at chance. Artifacts weren't hiding its signal; there isn't a decodable motor signal to begin with.
- **S7 (best decoder):** 97.3% raw → 99.1% cleaned. Its accuracy is real motor-cortex signal, not eyes or muscle.

**One subject was likely decoding eye movements.** For S17, removing the blink component dropped accuracy from 59.6% to 38.2%. In this task the cue appears on the left or right side of the screen, so eye movements can line up with the answer. Decoding from the eye component *alone* gave 61.3% for S17, compared with 48.2% for S6 and 40.4% for S7. With 45 trials this is suggestive, not proof (S17's raw score was not significant in the permutation test), but it is the kind of confound that can make a BCI look better than it is.

Code: `ica_cleaning.py` · Per-subject results: `ica_cleaning_20_subjects.csv`

## Fold-safe ICA validation

To address potential preprocessing leakage, ICA was fitted
exclusively on training recordings using leave-one-run-out
cross-validation across all 20 subjects.

| Condition | Mean accuracy |
|---|---:|
| Original EEG | 60.00% |
| Ocular-associated component removed | 60.44% |
| Selected component alone | 52.78% |

Component removal produced no statistically reliable change
in decoding accuracy (paired t(19) = 0.61, p = 0.551).

One ICA fit failed to converge, and one subject's selected
components were not automatically flagged as ocular artifacts.
Excluding these subjects did not materially change the conclusion.

These findings do not rule out physiological artifacts or
establish that decoding relies exclusively on motor cortical activity.

## Run-wise cross-validation 

To test whether random trial splitting inflated decoding accuracy,
I compared three validation methods across the same 20 subjects,
keeping the CSP–LDA decoder configuration unchanged.

| Validation method | Mean accuracy |
|---|---:|
| Random 5-fold CV | 58.7% |
| Random 3-fold CV | 56.3% |
| Leave-one-run-out CV | 60.0% |

Contrary to my original hypothesis, holding out entire runs
did not reduce mean classification accuracy.

Compared with random 3-fold CV, which uses the same number
of training trials, leave-one-run-out improved mean accuracy
by 3.69 percentage points (paired t(19) = 2.30, p = 0.033,
uncorrected).

These exploratory results do not establish generalization across
sessions or eliminate possible physiological confounds.

## Electrode subset comparison

Using leave-one-run-out validation, I compared classification
accuracy across three electrode configurations:

| Electrode group | Mean accuracy |
|---|---:|
| All 64 channels | 60.00% |
| 6 sensorimotor channels | 60.56% |
| 6 frontal channels | 52.56% |

Sensorimotor electrodes outperformed frontal electrodes
(p = 0.044, uncorrected), consistent with motor imagery
physiology, although this does not establish signal origin.

See [electrode-subsets](electrode-subsets/) for the full analysis.

## Mu-band lateralization and decoding accuracy

I investigated whether participants with stronger lateralized
mu-band (8–12 Hz) activity achieved higher decoding accuracy
across all 20 subjects.

| Comparison | Spearman ρ | p-value |
|---|---:|---:|
| Sensorimotor decoding accuracy | 0.47 | 0.043 |
| All-channel decoding accuracy | 0.54 | 0.016 |
| Sensorimotor accuracy (earlier baseline) | 0.24 | 0.296 |

The results provide preliminary evidence that lateralized
mu-band activity is associated with decoding performance.
However, this relationship was sensitive to baseline selection.

Subject 7 exhibited positive lateralization despite an increase
in average mu-band power relative to baseline. Therefore,
lateralization does not necessarily indicate desynchronization.

These exploratory findings do not establish causality or
directly measure signal-to-noise ratio.

See [mu-erd-lateralization](mu-erd-lateralization/) for the
full analysis.

## Mu-band temporal dynamics

To investigate baseline sensitivity, I measured mu-band
power at C3 and C4 across all 20 participants using
independent one-second spectral estimation windows.

![Mu-band power time course](mu-temporal-dynamics/timecourse.png)

| Time relative to cue | Mean power change |
|---|---:|
| −2 to −1 s (baseline) | 0.000 dB |
| −1 to 0 s | −0.323 dB |
| 0 to 1 s | −0.511 dB |
| 1 to 2 s | −0.670 dB |
| 2 to 3 s | −0.625 dB |

Pre-cue mu power decreased in 14 of 20 participants,
although the group-level reduction was not statistically
significant (t(19) = −1.976, p = 0.063).

This pattern is consistent with anticipatory readiness,
but residual activity and spontaneous fluctuations
cannot be ruled out.

See [mu-temporal-dynamics](mu-temporal-dynamics/).

## Pre-cue decoding negative control

I tested whether the decoder could distinguish the upcoming
movement class before the imagery cue appeared.

Both conditions used matched two-second windows,
independent band-pass filtering, CSP–LDA, and
leave-one-run-out cross-validation.

| Condition | Mean accuracy | p-value vs. 50% |
|---|---:|---:|
| Pre-cue (−2 to 0 s) | 48.89% | 0.581 |
| Post-cue (0.5 to 2.5 s) | 60.33% | 0.004 |

Post-cue accuracy exceeded pre-cue accuracy by
11.44 percentage points (paired t(19) = 3.295,
p = 0.0038, uncorrected).

These exploratory results support the interpretation that
decoding depends on task-related information appearing
after the cue. However, visual and ocular responses remain
potential confounds, and motor cortical origin has not
been established.

See [pre-cue-decoding](pre-cue-decoding/).

## Potential visual confounds

To investigate whether visual cue processing contributes
to decoding accuracy, I compared sensorimotor, frontal,
and posterior electrode subsets across all 20 participants.

| Electrode group | Mean accuracy |
|---|---:|
| All 64 channels | 60.00% |
| Sensorimotor | 60.56% |
| Posterior | 57.11% |
| Frontal | 52.56% |

Posterior decoding exceeded nominal chance
(p = 0.0030, one-sample t-test), but sensorimotor
decoding did not reliably outperform posterior decoding
(p = 0.324).

Subject 11 achieved 77.78% posterior decoding accuracy
compared with 44.44% sensorimotor accuracy.

These findings suggest that discriminative EEG information
varies spatially across participants. Visual processing
and visuospatial attention remain potential confounds,
although electrode location alone cannot establish
physiological signal origin.

See [visual-confounds](visual-confounds/).

## Frequency-specific decoding

I investigated whether mu/alpha-band or beta-band activity
contributed more strongly to regional decoding performance.

| Frequency band | Sensorimotor | Posterior |
|---|---:|---:|
| 7–30 Hz | 60.56% | 57.11% |
| 8–12 Hz | 60.67% | 56.44% |
| 13–30 Hz | 57.67% | 54.78% |

Neither region demonstrated a statistically reliable
advantage for the 8–12 Hz band over the 13–30 Hz band
(sensorimotor p = 0.107; posterior p = 0.603).

Subject 11 achieved 73.33% posterior alpha-band accuracy
and 66.67% posterior beta-band accuracy, although
broadband decoding remained superior at 77.78%.

These exploratory results do not establish that posterior
decoding is specifically driven by visual alpha activity.
Unequal frequency bandwidths also limit interpretation.

See [frequency-specific-decoding](frequency-specific-decoding/).

## What I learned
- **Data leakage:** I chose subject 1's settings using the same trials I scored them on, so part of the jump from 66% to 78% may be luck rather than a better method.
- **Cross-subject testing:** an untuned decoder already scored 88% on subject 2, so one high score says more about the person than the method. A pipeline has to be tested, unchanged, across many subjects.
- **Frequency choice matters:** a broad 1–40 Hz band fell to chance (50%) because slow waves and eye blinks swamp the mu signal.
- **Check if a difference is real:** subject 1's tuned recipe looked worse across 20 people (56.4% vs 58.7%), but differences between people swung about ±9 points, so a 2-point gap is noise (p = 0.28). Significance depends on the gap compared with the spread.

## Next steps
- Investigate the temporal distribution of posterior
  versus sensorimotor decoding accuracy.
- Evaluate the robustness of findings using an
  independent dataset (BCI Competition IV dataset 2a).
  
## Code
- [`eeg_motor_imagery_day1.ipynb`](eeg_motor_imagery_day1.ipynb): subjects 1 and 2, tuning experiments, with all outputs (written with Claude).
- [`eeg_20_subjects.py`](eeg_20_subjects.py): 20-subject analysis, tuned-recipe test and paired t-test (written by me).

To run them yourself, download the `.edf` files from PhysioNet. For the notebook, change the file path in the first code cell; for the script, put the files in a folder called `eegmmidb` next to it. Requires `mne`, `scikit-learn`, `scipy` and `matplotlib`.

## How this was made
I used two LLM's (large language model), ChatGPT and Claude, to tutor me throughout my research. Claude initially wrote the code in `eeg_motor_imagery_day1.ipynb` (subjects 1 and 2); I chose the experiments, made predictions before each tuning round, and interpreted the
results. I wrote `eeg_20_subjects.py` myself: the decoder function, the loop
over 20 subjects, the chart, the tuned-recipe test and the paired t-test. The ICA analysis (`ica_cleaning.py`) was written by me with the help of Claude and ChatGPT; I chose the tests and analyzed the results as well, along with the `fold_safe_ica.py` analysis. The electrode subset and mu-band lateralization analyses were implemented with assistance from ChatGPT. The mu-band temporal dynamics and pre-cue negative control analyses were implemented with assistance from ChatGPT. The visual confound and frequency-specific decoding
analyses were implemented by me, with coding assistance from Codex. I developed hypotheses and interpreted the experimental findings with scientific guidance. By the time this repository is complete, all of the code in it will be written by me.

