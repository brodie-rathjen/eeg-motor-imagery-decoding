# Electrode subset comparison
**Date:** 2026-12-20  
**Status:** Completed exploratory within-subject comparison.

## Scientific objective and hypothesis
Investigate whether decoding performance is spatially consistent with the neurophysiology of motor imagery. The researcher predicted that a small subset around sensorimotor regions might improve effective signal-to-noise ratio. This analysis measures accuracy, not SNR directly. Candidate channel groups were fixed before classification, with six channels and bilateral symmetry in each regional subset.

- Sensorimotor: FC3, FC4, C3, C4, CP3, CP4.
- Frontal: Fp1, Fp2, AF3, AF4, F3, F4.
- Reference: all 64 recording channels.

## Method
- PhysioNet EEG Motor Movement/Imagery dataset; S001–S020, runs R04/R08/R12, 160 Hz; 15 imagery trials/run, 45/subject, 900 total.
- Use raw EEG without ICA correction, independently filter each run to 7–30 Hz and epoch 0.5–2.5 s (321 samples), no baseline correction. Subset the same epoch arrays by channel before classification.
- Identical decoder hyperparameters: CSP (4 components) and LDA, fitted only on training trials.
- Leave-one-run-out validation: 30 training and 15 test trials per fold; three test folds.
- Primary comparison: paired subject-level accuracies for sensorimotor versus equal-sized frontal subset. Secondary comparison: sensorimotor versus all channels. Tests are exploratory, two-sided and unadjusted; fold results are not treated as independent subjects. Balanced accuracy reported descriptively.

## Results
| Channel group | Mean accuracy |
|---|---:|
| All 64 channels | 60.00% |
| Six sensorimotor channels | 60.56% |
| Six frontal channels | 52.56% |

- Sensorimotor minus frontal: +8.00 percentage points; 95% paired t CI +0.24 to +15.76 pp; t(19)=2.16, p=0.044 (unadjusted). Sensorimotor scores higher for 13 participants, lower for 6, and equal for 1.
- Sensorimotor minus all channels: +0.56 pp; 95% CI −4.29 to +5.40 pp; t(19)=0.24, p=0.813. Higher for 10, lower for 9, equal for 1.
- The all-channel reference exactly reproduced prior run-wise validation for every participant. All 180 fold scores and recording hashes were verified.

| Subject | All channels | Sensorimotor | Frontal |
|---|---:|---:|---:|
| S007 | 93.33% | 91.11% | 44.44% |
| S017 | 53.33% | 44.44% | 64.44% |

These contrasting participants were already examined in the earlier train-only ICA investigation. The observations are consistent with a relatively stronger sensorimotor signal in S007 and potentially informative frontal activity in S017, but neither establishes signal origin.

## Interpretation and limitations
The sensorimotor subset outperformed an equal-sized frontal subset on average, consistent with the hypothesis. The small sensorimotor subset did not reliably outperform the full montage; the lack of a statistically reliable difference is not proof of equivalence. Accuracy does not directly quantify signal-to-noise ratio, and decoding from electrodes over a region is not source localization. EEG volume conduction, reference choice, regional signal quality, cue-correlated ocular/visual activity, and limited trials may influence these results. The primary comparison is exploratory and its unadjusted p-value is near 0.05; no above-chance permutation test or independent dataset replication was performed. More direct class-dependent sensorimotor rhythmic power measures would help investigate individual variability.

## Reproduce
Reference analysis is ChatGPT-assisted and separate from the original repository. The original source repository has not been modified. The EDF recordings are not included. Place the same recordings in a directory using canonical filenames.

Python 3.12.16, MNE 1.11.0, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0.
```sh
pip install -r requirements.txt
python electrode_subsets.py --data-dir path/to/eegmmidb --out-dir results
```

The bundle contains the analysis script, subject- and fold-level scores, recording manifest with SHA-256 hashes, and JSON summary. Values are fractions; multiply by 100 to obtain percentages or percentage-point changes.
