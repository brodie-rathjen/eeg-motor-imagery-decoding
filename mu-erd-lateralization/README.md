# Mu-band lateralization and decoding accuracy
**Date:** 2026-12-20  
**Status:** Completed exploratory subject-level association analysis.

## Research question
Does class-dependent mu-band power lateralization at C3 and C4 relate to decoding accuracy across individuals? The researcher predicted a positive association, reasoning that a stronger discriminating physiological signal might support higher accuracy. Neither ERD magnitude nor classification accuracy directly measures signal-to-noise ratio.

## Method
- Same 20 subjects, 60 unique PhysioNet EEG Motor Movement/Imagery recordings and 900 imagery trials used in the previous investigations. Each input file's SHA-256 was checked against the earlier electrode-subset analysis.
- Independently filter each recording's C3/C4 signals to 8–12 Hz and compute squared Hilbert envelopes (mu power), matching the original subject-1 analysis.
- For each trial and electrode, compute 100 × (mean power in 0.5–2.5 s after cue / mean pre-cue power − 1). The primary baseline is −1 to 0 s (0 excluded); the earlier-baseline sensitivity analysis uses −2 to −1 s (−1 excluded).
- Negative percent change indicates ERD (suppression); positive indicates relative increased power. Average within each class before equally weighting both classes.
- Lateralization index = 0.5 × [(C3_left − C4_left) + (C4_right − C3_right)], with values expressed in percentage points of power change. For left-hand imagery C4 is contralateral; for right-hand imagery C3 is contralateral. A positive index indicates relatively lower contralateral power change, but **does not require actual negative power change** at either electrode.
- Primary comparison: Spearman rank correlation between the index and the previously computed **six-sensorimotor-channel** leave-one-run-out accuracy. Secondary: same index compared with previous all-channel accuracy. Sensitivity: the sensorimotor correlation computed with the earlier baseline. All comparisons are subject-level (n=20); 10,000 permutations of participant accuracy ranks with fixed seed 2026, using a two-sided absolute statistic and the +1 correction. Tests are exploratory and unadjusted. No classifier was newly fitted using the physiological index.

## Results

![Mu-band lateralization versus sensorimotor decoding for two pre-cue baselines](lateralization_accuracy.png)

| Correlation | Spearman rho | Two-sided permutation p |
|---|---:|---:|
| Sensorimotor accuracy, primary baseline | 0.465 | 0.0431 |
| All-channel accuracy, primary baseline | 0.539 | 0.0156 |
| Sensorimotor accuracy, earlier baseline | 0.244 | 0.2956 |

Using the primary baseline, 14 of 20 participants had positive lateralization (mean +4.74 pp). With the earlier baseline the mean was +2.23 pp. The primary association is positive but is sensitive to baseline choice.

| Subject | Primary lateralization (pp) | Earlier-baseline lateralization (pp) | Sensorimotor accuracy |
|---|---:|---:|---:|
| S007 | +16.94 | +15.67 | 91.11% |
| S017 | −18.01 | −3.64 | 44.44% |

A notable qualification: S007 showed **mean power increases** at both channels for both imagery classes under the primary baseline (left: C3 +4.01%, C4 +31.06%; right: C3 +4.53%, C4 +65.46%). Its positive average lateralization arose from the much larger relative ipsilateral power increase in the right-hand condition; the left-hand condition had the opposite lateralization. This result cannot be described as proof of contralateral ERD.

## Interpretation and limitations
The results provide preliminary evidence of an association between class-dependent mu power lateralization and decoding performance, but they do not robustly establish that stronger motor ERD explains accuracy. The earlier-baseline result is weaker, indicating sensitivity to baseline selection; it is essential to report both rather than select a favorable baseline. Offline filtering and Hilbert envelopes may smear activity near the cue; baseline may also differ with prior trials, attention, and ongoing activity. Percent change can be sensitive to low baseline power. The signed index combines conditions and can hide asymmetry. Scalp C3/C4 measurements do not localize neural sources or exclude residual artifacts. All scores and physiological measures derive from the same recordings, and the association is descriptive rather than a prospective prediction on an independent cohort. The tests do not establish subject-level decoding significance or causal mechanisms.

Next, inspect class-specific time courses and baseline power across the cohort, then consider testing the physiological relationship on an independent dataset.

## Reproduce
The ChatGPT-assisted reference analysis is separate from the original repository. The prior electrode-subset subject scores and recording manifest are included as fixed inputs (copied unchanged). EDF data are required and not included.
Python 3.12.16, MNE 1.11.0, NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8.

```sh
pip install -r requirements.txt
python mu_erd_lateralization.py --data-dir path/to/eegmmidb --out-dir results
```

Subject-level and trial-level CSVs, summary JSON and the scatter plot are included. Accuracy values are fractions, mu power changes are percent, and lateralization is in percentage points.
